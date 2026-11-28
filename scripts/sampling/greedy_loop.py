# 贪心解码为什么会转圈：Qwen3-0.6B-Base 从几个开头各生成 N 个 token，比较贪心和采样。
# 量两件事：
#   1. 重复率：生成的 N 个 token 里，以它结尾的 4-gram 在前面出现过的比例（分母是全部 N 个 token；越高越像在转圈）
#   2. 贪心那一段里，同一句话第 1、2、3……次出现时，模型给这句话的平均概率（Holtzman 等 2019 图 4 的做法）
# 采样用 Qwen3 模型卡推荐的非思考模式设置：温度 0.7、top-p 0.8、top-k 20；每个开头抽 SEEDS 次。
# 用法：python3 -I greedy_loop.py <模型目录> <输出 json>
# 依赖：torch、transformers。float32、CPU 上跑。
import json
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

md, out = sys.argv[1], sys.argv[2]
N, SEEDS = 160, 3
PROMPTS = ['我昨天在书店买了一本', '人工智能的发展', 'The history of the city', '从前有一座山，山上有一座庙。']
tok = AutoTokenizer.from_pretrained(md)
m = AutoModelForCausalLM.from_pretrained(md, dtype=torch.float32).eval()


def rep4(t):
    # 第 i 个 token 算“重复”：以它结尾的 4-gram 在前面出现过
    seen, hit = set(), 0
    for i in range(3, len(t)):
        g = tuple(t[i - 3:i + 1])
        if g in seen:
            hit += 1
        seen.add(g)
    return hit / max(1, len(t))


@torch.no_grad()
def gen(ids, **kw):
    o = m.generate(ids, max_new_tokens=N, min_new_tokens=N, pad_token_id=tok.eos_token_id, **kw)
    return o[0, ids.shape[1]:].tolist()


@torch.no_grad()
def token_probs(ids, new):
    full = torch.tensor([ids[0].tolist() + new])
    p = torch.softmax(m(full).logits[0].double(), -1)
    L = ids.shape[1]
    return [float(p[L - 1 + i, t]) for i, t in enumerate(new)]


def find_cycle(t):
    # 找贪心结果末尾的循环：从后往前找最短的周期 c，使最后 3c 个 token 以 c 为周期重复
    for c in range(2, len(t) // 3):
        tail = t[-3 * c:]
        if all(tail[i] == tail[i + c] for i in range(2 * c)):
            # 往前扩，找循环第一次开始的位置
            s = len(t) - 3 * c
            while s > 0 and t[s - 1] == t[s - 1 + c]:
                s -= 1
            return s, c
    return None


res = []
for text in PROMPTS:
    ids = tok(text, return_tensors='pt').input_ids
    g = gen(ids, do_sample=False)
    pg = token_probs(ids, g)
    cyc = find_cycle(g)
    loops = []
    if cyc:
        s, c = cyc
        k = 0
        while s + (k + 1) * c <= len(g):
            seg = pg[s + k * c: s + (k + 1) * c]
            loops.append(round(sum(seg) / len(seg), 4))
            k += 1
    samples = []
    for sd in range(SEEDS):
        torch.manual_seed(sd)
        t = gen(ids, do_sample=True, temperature=0.7, top_p=0.8, top_k=20)
        samples.append({'seed': sd, 'text': tok.decode(t), 'ids': t, 'rep4': round(rep4(t), 4)})
    row = {'prompt': text, 'greedy': {'text': tok.decode(g), 'ids': g, 'tokens': [tok.decode([x]) for x in g], 'rep4': round(rep4(g), 4),
                                      'cycle': cyc, 'loopMeanP': loops},
           'sampled': samples}
    res.append(row)
    print('==', text)
    print('  贪心 4-gram 重复率 %.1f%%，循环 %s，每一圈的平均概率 %s' % (rep4(g) * 100, cyc, loops))
    print('  贪心:', repr(tok.decode(g)[:300]))
    for s_ in samples:
        print('  采样 seed %d 重复率 %.1f%%: %r' % (s_['seed'], s_['rep4'] * 100, s_['text'][:120]))
json.dump({'model': 'Qwen/Qwen3-0.6B-Base', 'newTokens': N, 'sampling': {'temperature': 0.7, 'top_p': 0.8, 'top_k': 20}, 'rows': res},
          open(out, 'w'), ensure_ascii=False, indent=1)
