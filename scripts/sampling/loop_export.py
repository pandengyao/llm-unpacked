# 给 SamplingLoop.svelte 导出数据：从 greedy_loop.py 的结果里取一个开头，
# 把贪心和三次采样的输出按生成时的 token 序列切开，标出“以它结尾的 4-gram 在前面出现过”的 token。
# 直接用 greedy_loop.py 存下的 token ids（不 decode 再 encode：重新编码可能和生成时的序列不同，
# 例如“山上有庙”采样第 3 次重新编码后只有 158 个 token）。标记和重复率由同一份 ids 算出：
#   重复率 = 标记的 token 数 / 全部生成的 token 数（160），和 greedy_loop.py 的 rep4 一致，不一致就报错。
# 一个汉字可能被拆在几个 token 里，单独 decode 会出现“�”：这样的几个 token 合成一段显示，
# 这一段算不算重复取其中任何一个是否被标记；hits 仍按 token 数。
# 用法：python3 -I loop_export.py <模型目录（只用 tokenizer）> <sampling-greedy.json> <输出 json>
import json
import sys

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(sys.argv[1])
d = json.load(open(sys.argv[2], encoding='utf-8'))
PICK = ['我昨天在书店买了一本', '从前有一座山，山上有一座庙。']


def mark(ids):
    seen, rep = set(), []
    for i in range(len(ids)):
        hit = False
        if i >= 3:
            g = tuple(ids[i - 3:i + 1])
            hit = g in seen
            seen.add(g)
        rep.append(hit)
    return rep


def pieces(ids, rep):
    # 逐个 token 累加 decode，取新增的文字；解不出完整字符时先攒着，和后面的 token 合成一段
    out, start, prev = [], 0, ''
    for i in range(len(ids)):
        cur = tok.decode(ids[:i + 1])
        if cur.endswith('\ufffd') and i < len(ids) - 1:
            continue
        out.append([cur[len(prev):], int(any(rep[start:i + 1]))])
        start, prev = i + 1, cur
    assert ''.join(w for w, _ in out) == tok.decode(ids)
    return out


out = {'model': d['model'], 'newTokens': d['newTokens'], 'sampling': d['sampling'], 'rows': []}
for r in d['rows']:
    if r['prompt'] not in PICK:
        continue
    runs = [{'id': 'greedy', 'ids': r['greedy']['ids'], 'rep4': r['greedy']['rep4']}] + \
           [{'id': f"s{s['seed']}", 'ids': s['ids'], 'rep4': s['rep4']} for s in r['sampled']]
    row = {'prompt': r['prompt'], 'loopMeanP': r['greedy']['loopMeanP'], 'runs': []}
    for run in runs:
        ids = run['ids']
        rep = mark(ids)
        hits = sum(rep)
        rate = hits / len(ids)
        assert abs(round(rate, 4) - run['rep4']) < 1e-9, (r['prompt'], run['id'], rate, run['rep4'])
        toks = pieces(ids, rep)
        print(r['prompt'], run['id'], len(ids), '个 token，标记', hits, '个，重复率', round(rate, 4), '，显示成', len(toks), '段')
        row['runs'].append({'id': run['id'], 'n': len(ids), 'hits': hits, 'rep4': round(rate, 4), 'toks': toks})
    out['rows'].append(row)
json.dump(out, open(sys.argv[3], 'w'), ensure_ascii=False, separators=(',', ':'))
