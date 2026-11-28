# MTP 的第二个预测头为什么要知道“下一个 token 是什么”。
# 把 Qwen3-0.6B-Base 自己的分布当作“真实的语言”，比两种理想的第二头：
#   并行头（Gloeckle 等 2024 的做法）：只看到位置 i 的表示，不知道 t[i+1]。它最好也只能输出边缘分布
#       m(b) = Σ_a P(a) · P(b | a)，猜对 t[i+2] 的最高概率是 max_b m(b)。
#   串联模块（DeepSeek-V3 的做法）：输入里有 t[i+1] 的 embedding，最好能输出条件分布 P(b | a)，
#       猜对的最高概率是 Σ_a P(a) · max_b P(b | a)。
# a 只取下一个 token 概率最高的 K 个（覆盖的概率 C 写在输出里）。两个数都是条件于“主模型接的是这 K 个之一”：
#   P(a) 在这 K 个里重新归一化（除以 C），边缘分布 m 也用归一化后的 P(a) 算，总和为 1。
#   这是条件统计，不是完整分布下的最大正确率；完整分布的值在 [截断贡献, 截断贡献 + 1 − C] 之间，
#   截断贡献（没有除以 C 的值）另存为 parRaw、seqRaw。
# 用法：python3 -I mtp_branch.py <模型目录> <test.parquet> <输出 json>
# 依赖：torch、transformers、pandas。float32；有 MPS 就用 MPS。
import json
import sys

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

md, dp, out = sys.argv[1], sys.argv[2], sys.argv[3]
K, CTX, NPOS = 32, 64, 80
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
tok = AutoTokenizer.from_pretrained(md)
m = AutoModelForCausalLM.from_pretrained(md, dtype=torch.float32).to(dev).eval()
dec = lambda i: tok.decode([int(i)])


@torch.no_grad()
def branch(prefix):
    # prefix: 1-D token ids。返回 P(a) 的前 K 名、每个 a 之后的 P(b|a)、边缘分布
    # MPS 不支持 float64：logits 先搬回 CPU，再转 float64 做 softmax
    x = prefix[None].to(dev)
    pa = torch.softmax(m(x).logits[0, -1].cpu().double(), -1)
    va, ia = torch.topk(pa, K)
    xb = torch.cat([x.expand(K, -1), ia[:, None].to(dev)], 1)
    pb = torch.softmax(m(xb).logits[:, -1].cpu().double(), -1)  # [K, V]
    cov = va.sum()
    marg = ((va / cov)[:, None] * pb).sum(0)  # 条件于前 K 个分支的边缘分布，总和为 1
    return va, ia, pb, marg


def bounds(va, pb, marg):
    cov = float(va.sum())
    par = float(marg.max())
    seq = float((va * pb.max(1).values).sum()) / cov
    return par, seq, cov


# 1. 交互图用的几个开头
PROMPTS = ['我昨天在书店买了一本', '他打开冰箱，拿出一瓶', '会议推迟到了下', 'The cat sat on the']
rows = []
for text in PROMPTS:
    ids = tok(text, return_tensors='pt').input_ids[0]
    va, ia, pb, marg = branch(ids)
    par, seq, cov = bounds(va, pb, marg)
    mv, mi = torch.topk(marg, 6)
    a_rows = []
    for j in range(8):
        bv, bi = torch.topk(pb[j], 6)
        a_rows.append({'a': dec(ia[j]), 'p': round(float(va[j]), 4),
                       'next': [[dec(b), round(float(v), 4)] for v, b in zip(bv, bi)],
                       'pMargTop': round(float(pb[j, mi[0]]), 4)})  # 并行头的最好猜测在这个分支里的条件概率
    rows.append({'prompt': text, 'cover': round(cov, 4), 'par': round(par, 4), 'seq': round(seq, 4),
                 'parRaw': round(par * cov, 4), 'seqRaw': round(seq * cov, 4),
                 'marg': [[dec(b), round(float(v), 4)] for v, b in zip(mv, mi)], 'branches': a_rows})
    print(f'== {text}  前 {K} 个分支覆盖 {cov * 100:.1f}%')
    print(f'   条件于前 {K} 个分支：并行头最多猜对 {par * 100:.1f}%（猜“{dec(mi[0])}”），串联模块最多猜对 {seq * 100:.1f}%')
    for r in a_rows[:5]:
        print(f"   a = {r['a']!r} {r['p'] * 100:.1f}% → {[(w, round(p * 100, 1)) for w, p in r['next'][:3]]}")

# 2. 在 WikiText-2 测试集的一段文本上逐位置统计（每个位置只看前 CTX 个 token）
text = '\n'.join(t for t in pd.read_parquet(dp)['text'].tolist() if t.strip())
ids = tok(text, return_tensors='pt').input_ids[0]
start = 2000
P, S, C, PR, SR = [], [], [], [], []
for n in range(NPOS):
    t = start + n * 7
    va, ia, pb, marg = branch(ids[t - CTX:t])
    par, seq, cov = bounds(va, pb, marg)
    P.append(par); S.append(seq); C.append(cov); PR.append(par * cov); SR.append(seq * cov)
    if n % 20 == 0:
        print('pos', n, round(par, 3), round(seq, 3), round(cov, 3), flush=True)
avg = lambda v: sum(v) / len(v)
print(f'WikiText-2 {NPOS} 个位置，条件于前 {K} 个分支：并行头平均最多猜对 {avg(P) * 100:.1f}%，串联模块 {avg(S) * 100:.1f}%，前 {K} 个分支平均覆盖 {avg(C) * 100:.1f}%')
json.dump({'model': 'Qwen/Qwen3-0.6B-Base', 'K': K, 'rows': rows,
           'wiki': {'positions': NPOS, 'ctx': CTX, 'par': round(avg(P), 4), 'seq': round(avg(S), 4), 'cover': round(avg(C), 4),
                    'parRaw': round(avg(PR), 4), 'seqRaw': round(avg(SR), 4)}},
          open(out, 'w'), ensure_ascii=False, indent=1)
