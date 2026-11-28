# 采样页交互图（SamplingKnobs.svelte）用的真实分布：Qwen3-0.6B-Base 在两个开头之后给下一个 token 的 logits。
# 词表 151,936 个 token 全部保留：前 TOP 名逐个存（token 文本和 logit），其余按 logit 分箱存个数（箱宽 BIN），
# 交互图把每一箱当成“count 个 logit 等于箱中心的 token”来算温度和截断。
# 用法：python3 -I real_dist.py <模型目录> <输出 json>
# 依赖：torch、transformers（和 scripts/gqa/ 一样）。float32 计算。
import json
import math
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

md, out = sys.argv[1], sys.argv[2]
TOP, BIN = 300, 0.02
PROMPTS = [('flat', '我昨天在书店买了一本'), ('sharp', '中国的首都是北京，美国的首都是')]
tok = AutoTokenizer.from_pretrained(md)
m = AutoModelForCausalLM.from_pretrained(md, dtype=torch.float32).eval()
res = {'model': 'Qwen/Qwen3-0.6B-Base', 'vocab': m.config.vocab_size, 'top': TOP, 'bin': BIN, 'ctx': []}
for key, text in PROMPTS:
    ids = tok(text, return_tensors='pt').input_ids
    with torch.no_grad():
        lg = m(ids).logits[0, -1].double()
    s, idx = torch.sort(lg, descending=True)
    top = [[tok.decode([int(i)]), round(float(v), 4)] for v, i in zip(s[:TOP], idx[:TOP])]
    rest = s[TOP:]
    b = torch.floor(rest / BIN).long()
    uniq, cnt = torch.unique(b, return_counts=True)
    hist = sorted(([int(u), int(c)] for u, c in zip(uniq, cnt)), reverse=True)  # [箱号, 个数]，箱中心 = (箱号 + 0.5) × BIN
    # 分箱带来的误差：温度 1 时长尾合计的精确值和分箱值
    p = torch.softmax(lg, -1)
    exact_tail = float(p[idx[TOP:]].sum())
    z = torch.logsumexp(lg, 0)
    approx = sum(c * math.exp((u + 0.5) * BIN - float(z)) for u, c in hist)
    print(key, text, '切成', [tok.decode([int(i)]) for i in ids[0]])
    print('  前 10：', [(w, round(float(math.exp(v - float(z))) * 100, 2)) for w, v in top[:10]])
    print(f'  前 10 合计 {float(p[idx[:10]].sum()) * 100:.2f}%，前 {TOP} 以外合计 {exact_tail * 100:.3f}%（分箱后 {approx * 100:.3f}%）')
    res['ctx'].append({'id': key, 'text': text, 'tokens': [tok.decode([int(i)]) for i in ids[0]], 'topTokens': top, 'hist': hist})
json.dump(res, open(out, 'w'), ensure_ascii=False, separators=(',', ':'))
