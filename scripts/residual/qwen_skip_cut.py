# 残差流在训练好的模型里做了什么：Qwen3-0.6B-Base 实测。
# 1. 每一层加回主干的改动量有多大：‖子层输出‖ / ‖主干‖，以及一层前后主干方向的余弦。
# 2. 两种删法，每次只动一层（一个 block = 注意力 + FFN 两个子层），不再训练，量困惑度：
#    跳过：这一层什么都不加，h_out = h_in（只留主干）
#    切断：这一层不加回主干，h' = Attn(Norm(h))，h_out = FFN(Norm(h'))（只留子层，像没有残差的网络）
# 数据：WikiText-2 raw 测试集前 4 × 1024 个 token；float32；transformers 5.17。
# 用法：python3 qwen_skip_cut.py <模型目录> <test.parquet> <输出 json>
import sys, math, json, types
import torch, pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer

md, dp, outp = sys.argv[1], sys.argv[2], sys.argv[3]
torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained(md)
text = '\n'.join(t for t in pd.read_parquet(dp)['text'].tolist() if t.strip())
ids = tok(text, return_tensors='pt').input_ids[0]
SEQ, NSEQ = 1024, 4
chunks = [ids[i * SEQ:(i + 1) * SEQ] for i in range(NSEQ)]
m = AutoModelForCausalLM.from_pretrained(md, dtype=torch.float32, attn_implementation='sdpa').eval()
L = m.config.num_hidden_layers

def ppl():
    nll = n = 0
    for c in chunks:
        o = m(c[None], labels=c[None]); nll += o.loss.item() * (len(c) - 1); n += len(c) - 1
    return math.exp(nll / n)

# ---- 1. 改动量的大小（第一段 1024 个 token；第 0 个 token 单独报告，它常有极大的激活）
stats = []
def make_probe(li):
    layer = m.model.layers[li]
    def fwd(self, hidden_states, **kw):
        h = hidden_states
        a, _ = self.self_attn(hidden_states=self.input_layernorm(h), **kw)
        h1 = h + a
        f = self.mlp(self.post_attention_layernorm(h1))
        h2 = h1 + f
        def rel(x, base):  # 每个 token 的 ‖x‖/‖base‖，去掉第 0 个 token 取中位数
            r = (x[0].norm(dim=-1) / base[0].norm(dim=-1))
            return r[1:].median().item(), r[0].item()
        cos = torch.nn.functional.cosine_similarity(h2[0], h[0], dim=-1)
        rms = h[0].pow(2).mean(-1).sqrt()
        stats.append({'layer': li + 1, 'attn_rel': rel(a, h)[0], 'ffn_rel': rel(f, h1)[0],
                      'cos_in_out': cos[1:].median().item(), 'rms_in': rms[1:].median().item(),
                      'rms_in_tok0': rms[0].item(), 'rms_out': h2[0].pow(2).mean(-1).sqrt()[1:].median().item()})
        return h2
    return fwd
orig = [l.forward for l in m.model.layers]
for li, l in enumerate(m.model.layers): l.forward = types.MethodType(make_probe(li), l)
m(chunks[0][None])
for li, l in enumerate(m.model.layers): l.forward = orig[li]
for s in stats:
    print(f"layer {s['layer']:2d}: attn {s['attn_rel']:.3f}  ffn {s['ffn_rel']:.3f}  cos(in,out) {s['cos_in_out']:.3f}  rms {s['rms_in']:.2f} (tok0 {s['rms_in_tok0']:.1f})", flush=True)

# ---- 2. 跳过 / 切断，每次一层
base = ppl(); print('base', round(base, 3), flush=True)
def skip(self, hidden_states, **kw): return hidden_states
def cut(self, hidden_states, **kw):
    a, _ = self.self_attn(hidden_states=self.input_layernorm(hidden_states), **kw)
    return self.mlp(self.post_attention_layernorm(a))
res = []
for li in range(L):
    l = m.model.layers[li]
    l.forward = types.MethodType(skip, l); ps = ppl()
    l.forward = types.MethodType(cut, l); pc = ppl()
    l.forward = orig[li]
    res.append({'layer': li + 1, 'skip': ps, 'cut': pc})
    print(f'layer {li + 1:2d}: skip {ps:.2f}  cut {pc:.1f}', flush=True)
json.dump({'base': base, 'tokens': SEQ * NSEQ, 'stats': stats, 'ablate': res}, open(outp, 'w'), ensure_ascii=False, indent=1)
