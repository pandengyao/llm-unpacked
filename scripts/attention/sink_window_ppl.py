# StreamingLLM 式实验的小规模复现：Qwen3-0.6B-Base 在 WikiText-2 上，滑动窗口注意力里保留不保留开头几个 token，困惑度和各层的偏差。
# 做法：用 4D 加性掩码实现“每个词只看最近 W 个（含自己），外加开头 s 个”，一次前向算完（等价于每层缓存里只留这些 token 的 K、V；
#       被留下的 token 的 K、V 也是在同样的掩码下算出来的，和逐步生成时缓存里的内容一致）。
# 和 StreamingLLM 的差别：这里仍用原始位置编号做 RoPE，不在缓存内重新编号（论文 §3.2 是重新编号）；模型小得多，文本是 WikiText-2。
# 偏差：每层输出的隐藏状态和“全部前文”相比，相对 L2 误差 ‖Δh‖/‖h‖，在位置 START 以后的 token 上取平均。
# 用法：python3 -I sink_window_ppl.py <模型目录> <test.parquet> <输出 json> [总长度=2048] [窗口=256]
import sys, math, json, torch
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer

md, dp, outp = sys.argv[1], sys.argv[2], sys.argv[3]
T = int(sys.argv[4]) if len(sys.argv) > 4 else 2048
W = int(sys.argv[5]) if len(sys.argv) > 5 else 256
tok = AutoTokenizer.from_pretrained(md)
m = AutoModelForCausalLM.from_pretrained(md, dtype=torch.float32, attn_implementation='eager').eval()
txt = '\n'.join(t for t in pd.read_parquet(dp)['text'].tolist() if t.strip())
ids = tok(txt, return_tensors='pt').input_ids[0][:T][None]
T = ids.shape[1]

def mask(sinks, window):
    i = torch.arange(T)[:, None]; j = torch.arange(T)[None]
    ok = (j <= i) & ((i - j < window) | (j < sinks))
    out = torch.zeros(T, T); out[~ok] = float('-inf')
    return out[None, None]

START = 512
def run(sinks, window):
    with torch.no_grad():
        o = m(ids, attention_mask=mask(sinks, window), output_hidden_states=True)
    nll = torch.nn.functional.cross_entropy(o.logits[0][START - 1:-1], ids[0, START:], reduction='mean')
    return math.exp(float(nll)), [h[0, START:] for h in o.hidden_states[1:]]   # 28 层的输出

ppl_full, hs_full = run(0, T)
res = [{'sinks': None, 'window': None, 'label': '全部前文', 'ppl': round(ppl_full, 2), 'dev': [0.0] * len(hs_full)}]
print(f'tokens={T}, 统计位置 {START}..{T-1}, 窗口 W={W}')
print(f'全部前文           困惑度 {ppl_full:.2f}')
for s in (0, 1, 2, 4, 8):
    p, hs = run(s, W - s)
    dev = [float(((h - f).norm(dim=-1) / f.norm(dim=-1)).mean()) for h, f in zip(hs, hs_full)]
    print(f'开头 {s} + 最近 {W - s:<4} 困惑度 {p:,.2f}   各层偏差：第 1 层 {dev[0]:.3f}，第 14 层 {dev[13]:.3f}，第 28 层 {dev[-1]:.3f}')
    res.append({'sinks': s, 'window': W - s, 'label': f'开头 {s} + 最近 {W - s}', 'ppl': round(p, 2), 'dev': [round(x, 4) for x in dev]})
json.dump({'model': 'Qwen3-0.6B-Base', 'tokens': T, 'start': START, 'window': W, 'runs': res}, open(outp, 'w'), ensure_ascii=False)
