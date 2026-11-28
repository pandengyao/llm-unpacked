# RMSNorm 在训练好的模型里：Qwen3-0.6B-Base 实测。
# 1. 送进 RMSNorm 的向量（每层注意力前、FFN 前两处，共 56 处）：均方根多大、均值占均方根多少、
#    同一个向量做 LayerNorm（减均值）和做 RMSNorm，在乘可学习的逐维缩放 γ 之前，输出方向差多少（余弦）。
#    乘上逐维 γ 以后内积变成 Σ γ_j² a_j b_j，余弦一般会变，这里不量。
#    这一部分的均方根都不含 ε：rms = sqrt(mean(x²))。
# 2. 把 56 处 RMSNorm 加上最后那一处换成别的做法，不再训练，量困惑度（q_norm、k_norm 不动）：
#    layernorm：先减均值再除以标准差（同一组 γ，不加偏置）
#    fixed：不按每个 token 算，所有 token 都除以同一个数（这一处在校准文本上均方根的中位数）
#    none：不归一化，只乘 γ
# 数据：WikiText-2 raw 测试集前 4 × 1024 个 token；统计用第一段，fixed 的常数也用第一段（和测困惑度的文本重合，偏向它有利）。
# 用法：python3 qwen_norm_probe.py <模型目录> <test.parquet> <输出 json>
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

def ppl():
    nll = n = 0
    for c in chunks:
        o = m(c[None], labels=c[None]); nll += o.loss.item() * (len(c) - 1); n += len(c) - 1
    return math.exp(nll / n)

norms = []
for li, l in enumerate(m.model.layers):
    norms.append((f'L{li + 1}.attn', l.input_layernorm)); norms.append((f'L{li + 1}.ffn', l.post_attention_layernorm))
norms.append(('final', m.model.norm))
eps = m.config.rms_norm_eps

# ---- 1. 统计
rec = {}
def grab(name):
    def f(mod, inp, out): rec[name] = inp[0][0].detach()
    return f
hs = [mod.register_forward_hook(grab(n)) for n, mod in norms]
m(chunks[0][None])
for h in hs: h.remove()
stats = []
q = lambda t, p: torch.quantile(t, p).item()
for n, _ in norms:
    x = rec[n]                       # [T, d]
    rms = x.pow(2).mean(-1).sqrt()
    mu = x.mean(-1)
    ratio = (mu.abs() / rms)
    xc = x - mu[:, None]
    # 乘 γ 之前、不加偏置时，LayerNorm 的输出和 x − μ 同向，RMSNorm 的输出和 x 同向（ε 只给两边各乘一个正数），
    # 所以这里比的是 x − μ 和 x 的余弦。乘逐维 γ 以后的方向不在这个口径里。
    cos = torch.nn.functional.cosine_similarity(xc, x, dim=-1)
    r = rms[1:]
    # 输出字段：rms_* 是不含 ε 的均方根；mean_ratio_* 是 |μ| / rms；cos_ln_rms_*、cos_tok0 是乘 γ 之前两种输出方向的余弦
    stats.append({'name': n, 'rms_med': r.median().item(), 'rms_p05': q(r, 0.05), 'rms_p95': q(r, 0.95), 'rms_tok0': rms[0].item(),
                  'mean_ratio_med': ratio[1:].median().item(), 'mean_ratio_p99': q(ratio[1:], 0.99), 'mean_ratio_tok0': ratio[0].item(),
                  'cos_ln_rms_min': cos[1:].min().item(), 'cos_ln_rms_med': cos[1:].median().item(), 'cos_tok0': cos[0].item()})
    s = stats[-1]
    print(f"{n:9s} rms {s['rms_med']:8.2f} [{s['rms_p05']:.2f}, {s['rms_p95']:.2f}] tok0 {s['rms_tok0']:9.1f} | |mean|/rms med {s['mean_ratio_med']:.4f} p99 {s['mean_ratio_p99']:.4f} tok0 {s['mean_ratio_tok0']:.4f} | cos(LN,RMS) min {s['cos_ln_rms_min']:.5f}", flush=True)
consts = {n: s['rms_med'] for n, s in zip([n for n, _ in norms], stats)}

# ---- 2. 换掉归一化
def make(kind, name):
    def fwd(self, x):
        x32 = x.to(torch.float32)
        if kind == 'layernorm':
            xc = x32 - x32.mean(-1, keepdim=True)
            y = xc * torch.rsqrt(xc.pow(2).mean(-1, keepdim=True) + eps)
        elif kind == 'fixed':
            y = x32 / consts[name]
        elif kind == 'none':
            y = x32
        return self.weight * y.to(x.dtype)
    return fwd
orig = {n: mod.forward for n, mod in norms}
out = {'tokens': SEQ * NSEQ, 'stats': stats}
out['base'] = ppl(); print('base', round(out['base'], 3), flush=True)
for kind in ['layernorm', 'fixed', 'none']:
    for n, mod in norms: mod.forward = types.MethodType(make(kind, n), mod)
    try: p = ppl()
    except Exception as e: p = float('nan'); print('error', e)
    for n, mod in norms: mod.forward = orig[n]
    out[kind] = p; print(kind, p, flush=True)
# 只把最后那一处（送进输出层之前）换成 LayerNorm / 只把中间 56 处换成 LayerNorm，分开看
for label, sel in [('layernorm_final_only', ['final']), ('layernorm_blocks_only', [n for n, _ in norms if n != 'final'])]:
    for n, mod in norms:
        if n in sel: mod.forward = types.MethodType(make('layernorm', n), mod)
    p = ppl()
    for n, mod in norms: mod.forward = orig[n]
    out[label] = p; print(label, p, flush=True)
json.dump(out, open(outp, 'w'), ensure_ascii=False, indent=1)
