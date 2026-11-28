# 接 qwen_norm_probe.py：把 RMSNorm 换成“除以固定常数”或“不归一化”时，困惑度是 NaN。这里追查是在哪一层、哪个 token 上先溢出。
# 只跑第一段 1024 个 token，float32。每层输出后记录主干的最大绝对值，以及第 0 个 token 和其余 token 的均方根。
# 用法：python3 trace_overflow.py <模型目录> <test.parquet>
import sys, types
import torch, pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer

md, dp = sys.argv[1], sys.argv[2]
torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained(md)
text = '\n'.join(t for t in pd.read_parquet(dp)['text'].tolist() if t.strip())
ids = tok(text, return_tensors='pt').input_ids[0][:1024][None]
m = AutoModelForCausalLM.from_pretrained(md, dtype=torch.float32, attn_implementation='sdpa').eval()
norms = []
for l in m.model.layers: norms += [l.input_layernorm, l.post_attention_layernorm]
rec = {}
def grab(i):
    def f(mod, inp, out): rec[i] = inp[0][0].detach()
    return f
hs = [n.register_forward_hook(grab(i)) for i, n in enumerate(norms)]
m(ids)
for h in hs: h.remove()
consts = [rec[i][1:].pow(2).mean(-1).sqrt().median().item() for i in range(len(norms))]

def make(kind, c):
    def fwd(self, x):
        y = x / c if kind == 'fixed' else x
        return self.weight * y
    return fwd
orig = [n.forward for n in norms]
for kind in ('fixed', 'none'):
    for n, c in zip(norms, consts): n.forward = types.MethodType(make(kind, c), n)
    outs = {}
    def lh(li):
        def f(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            outs[li] = h[0].detach()
        return f
    hs = [l.register_forward_hook(lh(li)) for li, l in enumerate(m.model.layers)]
    m(ids)
    for h in hs: h.remove()
    print('==', kind)
    for li in range(len(m.model.layers)):
        h = outs[li]
        fin = torch.isfinite(h)
        r = h.pow(2).mean(-1).sqrt()
        print(f'  layer {li + 1:2d} 输出：最大绝对值 {h[fin].abs().max().item() if fin.any() else float("nan"):.3g}，非有限值 {int((~fin).sum())} 个，'
              f'第 0 个 token 均方根 {r[0].item():.3g}，其余 token 中位数 {r[1:].nan_to_num(float("inf")).median().item():.3g}', flush=True)
        if not fin.all(): break
    for n, f in zip(norms, orig): n.forward = f
