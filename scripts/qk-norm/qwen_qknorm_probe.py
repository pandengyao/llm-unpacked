# QK-Norm 在 Qwen3-0.6B-Base 里：实测。
# 1. 归一化之前 q、k 有多长：q_proj / k_proj 输出每个头的均方根（各层中位数、最大值）。
# 2. q_norm、k_norm 的逐维权重 γ：最大值，以及由它推出的分数上限 √d · max|γ_q| · max|γ_k|
#    （RMSNorm 之后每个头的 ‖q̂‖ ≤ max|γ_q|·√d，‖k̂‖ 同理，RoPE 是旋转、不改长度；分数 = q̂·k̂/√d）。
#    和实际出现的最大分数对比。
# 3. 去掉 q_norm、k_norm（q、k 直接用投影输出），不再训练，困惑度。
# 4. 导出交互图用的一行真实分数：句子“我昨天在书店买了一本小说”，最后一个 token 对 8 个 token 的分数（每层每头）。
# 数据：WikiText-2 raw 测试集前 4 × 1024 个 token；float32；transformers 5.17。
# 用法：python3 qwen_qknorm_probe.py <模型目录> <test.parquet> <输出 json>
import sys, math, json, types
import torch, pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

md, dp, outp = sys.argv[1], sys.argv[2], sys.argv[3]
torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained(md)
text = '\n'.join(t for t in pd.read_parquet(dp)['text'].tolist() if t.strip())
ids = tok(text, return_tensors='pt').input_ids[0]
SEQ, NSEQ = 1024, 4
chunks = [ids[i * SEQ:(i + 1) * SEQ] for i in range(NSEQ)]
m = AutoModelForCausalLM.from_pretrained(md, dtype=torch.float32, attn_implementation='eager').eval()
cfg = m.config
H, KV, D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim

def ppl():
    nll = n = 0
    for c in chunks:
        o = m(c[None], labels=c[None]); nll += o.loss.item() * (len(c) - 1); n += len(c) - 1
    return math.exp(nll / n)

cap = {}
def pre(li):
    def f(mod, args, kwargs): cap[li] = (kwargs['hidden_states'][0].detach(), kwargs['position_embeddings'])
    return f
hooks = [l.self_attn.register_forward_pre_hook(pre(li), with_kwargs=True) for li, l in enumerate(m.model.layers)]

def scores_for(li, x, pe):
    a = m.model.layers[li].self_attn
    T = x.shape[0]
    qr = a.q_proj(x).view(T, H, D); kr = a.k_proj(x).view(T, KV, D)
    qn = a.q_norm(qr); kn = a.k_norm(kr)
    cos, sin = pe
    qn2, kn2 = apply_rotary_pos_emb(qn.transpose(0, 1)[None], kn.transpose(0, 1)[None], cos, sin)
    qr2, kr2 = apply_rotary_pos_emb(qr.transpose(0, 1)[None], kr.transpose(0, 1)[None], cos, sin)
    rep = H // KV
    s = (qn2[0] @ kn2[0].repeat_interleave(rep, 0).transpose(1, 2)) / math.sqrt(D)      # [H, T, T]
    s_raw = (qr2[0] @ kr2[0].repeat_interleave(rep, 0).transpose(1, 2)) / math.sqrt(D)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
    return qr, kr, s, s_raw, mask

m(chunks[0][:512][None])
layers = []
for li in range(cfg.num_hidden_layers):
    x, pe = cap[li]
    a = m.model.layers[li].self_attn
    qr, kr, s, s_raw, mask = scores_for(li, x, pe)
    qrms = qr.pow(2).mean(-1).sqrt()[1:]; krms = kr.pow(2).mean(-1).sqrt()[1:]
    gq, gk = a.q_norm.weight.abs().max().item(), a.k_norm.weight.abs().max().item()
    bound = math.sqrt(D) * gq * gk
    sm = s[:, mask].abs().max().item(); srm = s_raw[:, mask].abs().max().item()
    layers.append({'layer': li + 1, 'q_rms_med': qrms.median().item(), 'q_rms_max': qrms.max().item(), 'k_rms_med': krms.median().item(), 'k_rms_max': krms.max().item(),
                   'gq_max': gq, 'gk_max': gk, 'gq_mean': a.q_norm.weight.abs().mean().item(), 'gk_mean': a.k_norm.weight.abs().mean().item(),
                   'bound': bound, 'score_absmax': sm, 'score_absmax_raw': srm})
    L_ = layers[-1]
    print(f"L{li + 1:2d} q rms med {L_['q_rms_med']:6.2f} max {L_['q_rms_max']:7.2f} | k rms med {L_['k_rms_med']:6.2f} max {L_['k_rms_max']:7.2f} | γq max {gq:6.2f} γk max {gk:6.2f} bound {bound:8.1f} | max|score| {sm:6.2f}  (raw q·k/√d {srm:8.1f})", flush=True)

# ---- 4. 交互图用的句子
sent = '我昨天在书店买了一本小说'
sids = tok(sent, return_tensors='pt').input_ids
pieces = [tok.decode([t]) for t in sids[0]]
print('tokens', pieces)
m(sids)
rows = {}
for li in range(cfg.num_hidden_layers):
    x, pe = cap[li]
    _, _, s, _, _ = scores_for(li, x, pe)
    rows[li + 1] = [[round(v, 4) for v in s[h, -1].tolist()] for h in range(H)]
for h in hooks: h.remove()

# ---- 3. 去掉 q_norm、k_norm
out = {'tokens': SEQ * NSEQ, 'layers': layers, 'sentence': pieces, 'rows': rows}
out['base'] = ppl(); print('base', out['base'], flush=True)
ident = lambda self, x: x
saved = []
for l in m.model.layers:
    for nm in ('q_norm', 'k_norm'):
        mod = getattr(l.self_attn, nm); saved.append((mod, mod.forward)); mod.forward = types.MethodType(ident, mod)
out['no_qknorm'] = ppl(); print('no_qknorm', out['no_qknorm'], flush=True)
for mod, f in saved: mod.forward = f
json.dump(out, open(outp, 'w'), ensure_ascii=False, indent=1)
