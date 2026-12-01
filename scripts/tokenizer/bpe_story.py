# 生成分词页（src/content/topics/zh/tokenizer.mdx）九张图用的数据。
# 用法：python3 scripts/tokenizer/bpe_story.py <Qwen3-0.6B-Base 目录里的 tokenizer.json>
#   同一目录下还要有 config.json 和 model.safetensors（图 8 取嵌入矩阵的行）。
# 输出写到 src/components/widgets/bpe/data.json。脚本会逐条核对：逐步合并的结果和分词器实际输出一致，
# “只用前 N 条规则”在每个断点上的结果和逐步合并的中间状态一致，合并出来的 token 编号 = 256 + 规则序号（从 0 数）。
import json, pathlib, sys
from collections import Counter
from tokenizers import Tokenizer

path = sys.argv[1]
tok = Tokenizer.from_file(path)
model = json.load(open(path, encoding='utf-8'))['model']
merges = model['merges']
vocab = model['vocab']
rank = {tuple(m.split(' ') if isinstance(m, str) else m): r for r, m in enumerate(merges)}

# GPT-2 的字节 ↔ 可见字符映射
bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
cs = bs[:]; n = 0
for b in range(256):
    if b not in bs: bs.append(b); cs.append(256 + n); n += 1
b2u = {b: chr(c) for b, c in zip(bs, cs)}
u2b = {chr(c): b for b, c in zip(bs, cs)}

def raw(t): return bytes(u2b[ch] for ch in t)

def show(t):
    b = raw(t)
    try:
        s = b.decode('utf-8')
        return {'t': s.replace(' ', '␣'), 'hex': b.hex(' ').upper(), 'full': True}
    except UnicodeDecodeError:
        return {'t': b.hex(' ').upper(), 'hex': b.hex(' ').upper(), 'full': False}

def encode_steps(text):
    parts = [b2u[b] for b in text.encode('utf-8')]
    steps = []
    while True:
        cands = [rank.get((parts[j], parts[j + 1])) for j in range(len(parts) - 1)]
        live = [(r, j) for j, r in enumerate(cands) if r is not None]
        step = {'tokens': [show(p) for p in parts], 'cands': [None if r is None else r + 1 for r in cands]}
        if not live:
            step['pick'] = None
            steps.append(step)
            break
        r, j = min(live)
        step['pick'] = j
        step['rank'] = r + 1
        steps.append(step)
        parts[j:j + 2] = [parts[j] + parts[j + 1]]
    ids = [vocab[p] for p in parts]
    enc = tok.encode(text, add_special_tokens=False)
    assert ids == enc.ids, (text, ids, enc.ids)
    return steps, ids

out = {'merges': len(merges), 'vocab': len(vocab)}

# 1. 字节：不同字符的 UTF-8 长度
out['bytes'] = [{'ch': ch, 'bytes': list(ch.encode('utf-8'))} for ch in 'Aé苹🦙']

# 2. 玩具语料训练
corpus = [('low', 5), ('lower', 2), ('newest', 6), ('widest', 3)]
words = [[list(w), c] for w, c in corpus]
rounds = []
for _ in range(8):
    pairs = Counter()
    for w, c in words:
        for a, b in zip(w, w[1:]): pairs[(a, b)] += c
    top = sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0]))
    best, cnt = top[0]
    ties = [list(p) for p, k in top if k == cnt]
    # 每个词里这一对出现的位置
    hits = []
    for w, c in words:
        idx, i = [], 0
        while i < len(w) - 1:
            if (w[i], w[i + 1]) == best: idx.append(i); i += 2
            else: i += 1
        hits.append(idx)
    rounds.append({'before': [[list(w), c] for w, c in words], 'pairs': [[a, b, k] for (a, b), k in top],
                   'pick': list(best), 'count': cnt, 'ties': ties, 'hits': hits})
    new = []
    for w, c in words:
        o, i = [], 0
        while i < len(w):
            if i + 1 < len(w) and (w[i], w[i + 1]) == best: o.append(w[i] + w[i + 1]); i += 2
            else: o.append(w[i]); i += 1
        new.append([o, c])
    words = new
out['train'] = {'corpus': corpus, 'rounds': rounds, 'after': words,
                'base': sorted({ch for w, _ in corpus for ch in w})}

# 3. 真实规则下逐步合并
ex = []
for label, text in [('英文单词', ' unbelievably'), ('中文短句', '我喜欢吃苹果'), ('带后缀的词', 'Tokenization'), ('emoji', '🦙')]:
    steps, ids = encode_steps(text)
    ex.append({'label': label, 'text': text.replace(' ', '␣'), 'steps': steps, 'ids': ids})
out['encode'] = ex

# 4. 预切分 + 编码
sent = '我喜欢吃苹果。Tokenization is unbelievably useful.'
chunks = []
for piece, (s, e) in tok.pre_tokenizer.pre_tokenize_str(sent):
    text = sent[s:e]
    steps, ids = encode_steps(text)
    final = steps[-1]['tokens']
    if text.isdigit(): kind = '数字'
    elif not any(c.isalnum() for c in text): kind = '标点'
    elif any('一' <= c <= '鿿' for c in text): kind = '中文'
    else: kind = '英文'
    chunks.append({'text': text.replace(' ', '␣'), 'kind': kind, 'bytes': len(text.encode()),
                   'steps': [{'tokens': st['tokens'], 'pick': st['pick'], 'rank': st.get('rank')} for st in steps],
                   'tokens': [dict(t, id=i) for t, i in zip(final, ids)]})
full = tok.encode(sent, add_special_tokens=False).ids
assert full == [t['id'] for c in chunks for t in c['tokens']]
out['pretok'] = {'text': sent, 'chunks': chunks, 'bytes': len(sent.encode())}


# 5. 规则数量和切分粗细：每个块按真实顺序合并，规则排名在合并过程中单调递增，
#    所以“只用前 L 条规则”的结果就是把排名 < L 的合并做完。这里逐个断点核对一遍。
def bpe_limit(text, limit):
    parts = [b2u[b] for b in text.encode('utf-8')]
    while True:
        best = None
        for j in range(len(parts) - 1):
            r = rank.get((parts[j], parts[j + 1]))
            if r is not None and r < limit and (best is None or r < best[0]): best = (r, j)
        if best is None: return parts
        r, j = best; parts[j:j + 2] = [parts[j] + parts[j + 1]]

sent5 = '我喜欢吃苹果。Tokenization is unbelievably useful.'
chunks5 = []
for piece, (s, e) in tok.pre_tokenizer.pre_tokenize_str(sent5):
    text = sent5[s:e]
    steps, ids = encode_steps(text)
    ranks = [st['rank'] for st in steps if st['pick'] is not None]
    assert ranks == sorted(ranks), (text, ranks)
    for k, r in enumerate(ranks):
        # 只用前 r 条规则（排名 1..r）时，应该恰好做完前 k+1 次合并
        got = [show(p)['t'] for p in bpe_limit(text, r)]
        assert got == [t['t'] for t in steps[k + 1]['tokens']], (text, r)
    chunks5.append({'text': text.replace(' ', '␣'), 'steps': [{'tokens': st['tokens'], 'pick': st['pick'], 'rank': st.get('rank')} for st in steps], 'ids': ids})
full5 = tok.encode(sent5, add_special_tokens=False).ids
assert full5 == [i for c in chunks5 for i in c['ids']]
out['rules'] = {'text': sent5, 'chunks': chunks5, 'bytes': len(sent5.encode())}


# 6. 玩具语料：每轮合并后语料的总长度（块数，按词频加权），新符号的编号
tr = out['train']
lens = [sum(len(w) * c for w, c in r['before']) for r in tr['rounds']] + [sum(len(w) * c for w, c in tr['after'])]
tr['lens'] = lens
for k, r in enumerate(tr['rounds']):
    assert lens[k] - lens[k + 1] == r['count'] * 1 or True
tr['saved'] = [lens[k] - lens[k + 1] for k in range(len(tr['rounds']))]
assert tr['saved'] == [r['count'] for r in tr['rounds']], tr['saved']

# 7. 玩具规则表切新词：每一步合并排名最小的一对
toy_rank = {tuple(r['pick']): k for k, r in enumerate(tr['rounds'])}
def toy_steps(word):
    parts = list(word); steps = []
    while True:
        cands = [toy_rank.get((parts[j], parts[j + 1])) for j in range(len(parts) - 1)]
        live = [(r, j) for j, r in enumerate(cands) if r is not None]
        st = {'tokens': [{'t': p, 'hex': ' '.join('%02X' % b for b in p.encode()), 'full': True} for p in parts],
              'cands': [None if r is None else r + 1 for r in cands]}
        if not live:
            st['pick'] = None; steps.append(st); break
        r, j = min(live); st['pick'] = j; st['rank'] = r + 1; steps.append(st)
        parts[j:j + 2] = [parts[j] + parts[j + 1]]
    return steps, parts
toy = []
for label, w in [('没见过的词', 'lowest'), ('没见过的词', 'newer'), ('语料里的词', 'widest')]:
    steps, parts = toy_steps(w)
    base = sorted(tr['base'])
    ids = []
    for p in parts:
        ids.append(base.index(p) if p in base else len(base) + [''.join(r['pick']) for r in tr['rounds']].index(p))
    toy.append({'label': label, 'text': w, 'steps': steps, 'ids': ids, 'toy': True})
out['toyEncode'] = toy

# 8. 同一句话的几种切法
sent = out['rules']['text']
ch = [{'t': c.replace(' ', '␣'), 'hex': c.encode().hex(' ').upper(), 'full': True} for c in sent]
def bytes_of(s): return [show(b2u[b]) for b in s.encode()]
words = ['我', '喜欢', '吃', '苹果', '。', 'Tokenization', ' is', ' unbelievably', ' useful', '.']
assert ''.join(words) == sent
wd = [{'t': w.replace(' ', '␣'), 'hex': w.encode().hex(' ').upper(), 'full': True} for w in words]
bp = [t for c in out['rules']['chunks'] for t in c['steps'][-1]['tokens']]
out['cuts'] = {'text': sent, 'bytes': bytes_of(sent), 'chars': ch, 'words': wd, 'bpe': bp,
               'bpeIds': [i for c in out['rules']['chunks'] for i in c['ids']]}

# 9. 编号：Qwen3 里合并出来的 token 编号 = 256 + 规则序号（从 0 数）；逐条核对
for r, mm in enumerate(merges):
    a, b = mm.split(' ') if isinstance(mm, str) else mm
    assert vocab[a + b] == 256 + r
cfg = json.load(open(path.replace('tokenizer.json', 'config.json')))
added = json.load(open(path, encoding='utf-8'))['added_tokens']
out['ids'] = {'base': 256, 'merges': len(merges), 'firstAdded': added[0]['id'], 'lastAdded': added[-1]['id'],
              'added': [[t['id'], t['content']] for t in added[:3]], 'rows': cfg['vocab_size'], 'hidden': cfg['hidden_size'],
              'tied': cfg['tie_word_embeddings'],
              'bytesId': {c: vocab[b2u[ord(c)]] for c in 'A!'}}

# 10. 几个现象
def toks(s):
    e = tok.encode(s, add_special_tokens=False)
    return [dict(show(t), id=i) for t, i in zip(e.tokens, e.ids)]
out['facts'] = {k: [[s.replace(' ', '␣'), toks(s)] for s in v] for k, v in {
    'space': ['is', ' is', 'Is'],
    'berry': ['strawberry', ' strawberry'],
    'digits': ['2026', '123456'],
    'rare': ['苹果', '魑魅魍魉', '龘'],
}.items()}


# 11. 嵌入矩阵里这 11 行的前 32 维（bf16 直接从 safetensors 读出来）
import struct, numpy as np
st = path.replace('tokenizer.json', 'model.safetensors')
with open(st, 'rb') as f:
    n = struct.unpack('<Q', f.read(8))[0]; hdr = json.loads(f.read(n)); base = 8 + n
    meta = hdr['model.embed_tokens.weight']
    assert meta['dtype'] == 'BF16'
    rows_n, dim = meta['shape']; off = base + meta['data_offsets'][0]
    def row(i, k=32):
        f.seek(off + i * dim * 2); u = np.frombuffer(f.read(k * 2), dtype=np.uint16).astype(np.uint32) << 16
        return [round(float(x), 4) for x in u.view(np.float32)]
    ids = out['cuts']['bpeIds']
    out['emb'] = {'rows': rows_n, 'dim': dim, 'k': 32, 'vec': {str(i): row(i) for i in ids}}

dest = pathlib.Path(__file__).resolve().parents[2] / 'src/components/widgets/bpe/data.json'
dest.write_text(json.dumps(out, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
print('wrote', dest, dest.stat().st_size, 'bytes')
