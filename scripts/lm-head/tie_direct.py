# 共用输入表和输出头（tie_word_embeddings）的一个后果：如果中间各层什么都不做，模型会预测“重复上一个词”。
# 对 Qwen3-0.6B-Base（输入表和输出头是同一个张量）比较两条路：
#   跳过各层：h = 最后的 RMSNorm(e_x)，logits = E · h（e_x 是 token x 的输入向量，E 是同一张表）
#   完整模型：只输入一个 token x，跑完 28 层，看它预测的下一个 token
# 统计在 WikiText-2 测试集里出现过的 token 上做；另外给交互图导出几个 token 的前 5 名。
# 用法：python3 -I tie_direct.py <模型目录> <test.parquet> <输出 json>
# 依赖：torch、transformers、pandas（和 scripts/gqa/ 一样）。
import json
import sys

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

md, dp, out = sys.argv[1], sys.argv[2], sys.argv[3]
tok = AutoTokenizer.from_pretrained(md)
m = AutoModelForCausalLM.from_pretrained(md, dtype=torch.float32).eval()
E = m.model.embed_tokens.weight.data
assert m.lm_head.weight.data_ptr() == E.data_ptr(), '输入表和输出头不是同一个张量'
norm = m.model.norm

text = '\n'.join(t for t in pd.read_parquet(dp)['text'].tolist() if t.strip())
ids = tok(text, return_tensors='pt').input_ids[0]
uniq = torch.unique(ids)
print('WikiText-2 测试集 token 数', len(ids), '不同 token', len(uniq))
# 真实文本里“下一个 token 和这一个相同”有多常见
print('真实文本里紧接着重复同一个 token 的比例 %.2f%%' % ((ids[1:] == ids[:-1]).float().mean() * 100))


@torch.no_grad()
def direct(x):  # x: [n] token ids → [n, V] logits
    return norm(E[x]) @ E.T


@torch.no_grad()
def full(x):  # 每个 token 单独输入，取它后面一个位置的 logits
    return m(x[:, None]).logits[:, -1]


def stats(fn, name):
    top1_self, p_self, miss = 0, 0.0, []
    for i in range(0, len(uniq), 256):
        x = uniq[i:i + 256]
        lg = fn(x)
        s = lg.gather(1, x[:, None])
        rank = (lg > s).sum(1)  # 有几个 token 的分数比 x 自己高
        top1_self += (rank == 0).sum().item()
        for j in torch.nonzero(rank > 0).flatten().tolist():  # 没把自己排第一的：记下它和排第一的 token
            miss.append([tok.decode([int(x[j])]), int(rank[j]) + 1, tok.decode([int(lg[j].argmax())])])
        p_self += torch.softmax(lg, -1).gather(1, x[:, None]).sum().item()
    n = len(uniq)
    print(f'{name}: 把自己排第一 {top1_self} / {n}（{top1_self / n * 100:.2f}%），给自己的平均概率 {p_self / n * 100:.2f}%')
    if len(miss) <= 20:
        print(f'  没把自己排第一的: {miss}')
    return top1_self / n, p_self / n, top1_self, miss


sd = stats(direct, '跳过各层')
sf = stats(full, '完整模型')

# 给交互图的几个 token：中英文各几个常见词
words = ['书', '北京', '我们', '猫', '学习', ' the', ' of', ' United', ' Harry', ' New']
rows = []
for w in words:
    t = tok(w, add_special_tokens=False).input_ids
    assert len(t) == 1, (w, t)
    x = torch.tensor(t)
    row = {'w': w, 'id': t[0]}
    for key, fn in (('direct', direct), ('full', full)):
        lg = fn(x)[0]
        p = torch.softmax(lg, -1)
        top = torch.topk(p, 5)
        rank = int((lg > lg[t[0]]).sum())
        row[key] = {'top': [[tok.decode([int(i)]), round(float(v), 4)] for v, i in zip(top.values, top.indices)],
                    'selfRank': rank + 1, 'selfP': round(float(p[t[0]]), 4)}
    rows.append(row)
    print(w, '| 跳过各层', row['direct']['top'][:3], '自己排第', row['direct']['selfRank'],
          '| 完整模型', row['full']['top'][:3], '自己排第', row['full']['selfRank'])

# 比例四舍五入后可能显示成 1，所以另存成功个数，界面用“个数 / n”显示，不让舍入掩盖例外
json.dump({'n': len(uniq), 'direct': {'top1Self': round(sd[0], 4), 'top1SelfCount': sd[2], 'pSelf': round(sd[1], 4), 'miss': sd[3]},
           'full': {'top1Self': round(sf[0], 4), 'top1SelfCount': sf[2], 'pSelf': round(sf[1], 4)},
           'repeatRate': round(float((ids[1:] == ids[:-1]).float().mean()), 4), 'rows': rows},
          open(out, 'w'), ensure_ascii=False, indent=1)
