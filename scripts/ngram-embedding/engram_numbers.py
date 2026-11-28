# N-gram 查表（Engram）页用到的数字。只用标准库。
#
# 1. DeepSeek-V4.1-Flash 的表有多大、每个 token 读几行：照 config.json 和 inference/engram.py 的写法复算。
#    config 字段：engram_layer_ids [1, 14]、engram_max_ngram_size 4（查 2、3、4 三种长度）、engram_n_heads 8、
#    engram_head_dim 256、engram_vocab_size 16000000、engram_num_embeddings [384006168, 384016682]、
#    vocab_size 129280、engram_compressed_vocab_size 99092、hidden_size 5120、moe_intermediate_size 2304。
#    engram.py 的 EngramLayout：每一层、每种长度、每个头各占一段行，行数是从 16,000,000 往上找、没用过的下一个质数。
# 2. 一个数学上界：engram.py 里同一种长度的 8 个头先算同一个整数 rolling（各 token 编号乘一个奇数再异或），
#    再分别对 8 个不同的质数取余。两个 n-gram 的 rolling 不同时，它们在某几个头上落进同一行，
#    等价于这几个质数的乘积整除两个 rolling 的差；差的绝对值小于 2^63，而三个大于 1600 万的质数相乘已经超过 2^63，
#    所以最多在 2 个头上撞到同一行。rolling 本身相同（不同的 n-gram 异或出同一个数）的情况这个上界管不到。
# 3. 交互图 src/components/widgets/EngramHash.svelte 的示意数字：同一套哈希写法，换成小编号、小质数，数一数“每个头都撞上”的对数。
# 用法：python3 -I engram_numbers.py

from itertools import combinations


def is_prime(n):
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    i = 3
    while i * i <= n:
        if n % i == 0:
            return False
        i += 2
    return True


def next_prime(start, seen):
    c = start + 1
    while not is_prime(c) or c in seen:
        c += 1
    return c


# ── 1. V4.1-Flash ───────────────────────────────
layers, max_n, heads, head_dim, start = [1, 14], 4, 8, 256, 16_000_000
num_embeddings = [384_006_168, 384_016_682]
seen, rows_per_layer, all_primes = set(), [], []
for _ in layers:
    total = 0
    for _ in range(max_n - 1):
        cur = start - 1
        for _ in range(heads):
            cur = next_prime(cur, seen)
            seen.add(cur)
            total += cur
            all_primes.append(cur)
    rows_per_layer.append(total)
print('每层的行数（按 engram.py 复算）:', rows_per_layer, '；config:', num_embeddings, '；一致' if rows_per_layer == num_embeddings else '；不一致！')
params = sum(num_embeddings) * head_dim
print(f'表的参数: {sum(num_embeddings):,} 行 × {head_dim} = {params/1e9:.1f}B')
reads = len(layers) * (max_n - 1) * heads
print(f'每个 token 读 {len(layers)} 层 × {max_n - 1} 种长度 × {heads} 个头 = {reads} 行，共 {reads * head_dim:,} 个数')
expert = 3 * 5120 * 2304
print(f'对照：一个路由专家（SwiGLU，5120 → 2304 → 5120）{expert/1e6:.1f}M 个参数；196.6B 够做 {params/expert:,.0f} 个这样的专家')
print(f'每个 token 读到的表参数只占全表的 {reads*head_dim/params:.1e}；被选中的一个专家要用到它全部 {expert/1e6:.1f}M 个参数')
print(f'词表压缩：129,280 → 99,092，少了 {(1 - 99092/129280)*100:.1f}%（论文 §2.2 在 128K 词表上写 23%）')
p_min = min(all_primes)
print(f'最小的质数 {p_min:,}；两个相乘 {p_min**2:.2e}，三个相乘 {p_min**3:.2e}；2^63 = {2**63:.2e}')
print('  → 两个 rolling 不同的同阶 n-gram，8 个头里最多 2 个头撞到同一行')
print()

# ── 2. 交互图的示意 ──────────────────────────────
# 一段话按论文图 7 的切法分成 16 个 token；编号是示意（按首次出现排序再加 101），乘数是小奇数，质数取 11、13、17、19
tokens = ['中国', '四大', '发明', '包括', '：', '造纸', '术', '、', '指南', '针', '、', '火药', '和', '印刷', '术', '。']
ids, vocab = [], {}
for tk in tokens:
    vocab.setdefault(tk, 101 + len(vocab))
    ids.append(vocab[tk])
# 两个奇数乘数（示意）。乘数是挑过的：让默认选中的“四大 发明”在 2 个头时仍和一个 n-gram 全撞上，方便看；
# 挑出来的这组，1、2、3 个头时全撞上的对数（9、1、0）和随机哈希的期望（9.55、0.73、0.04）相近。
M0, M1 = 40001, 9973
PRIMES = [11, 13, 17, 19]
grams = {}
for t in range(1, len(ids)):
    key = (tokens[t - 1], tokens[t])
    grams.setdefault(key, (ids[t] * M0) ^ (ids[t - 1] * M1))
print(f'这段话里不同的 2-gram 有 {len(grams)} 个')
for k in range(1, 5):
    pr = PRIMES[:k]
    slots = {g: tuple(v % p for p in pr) for g, v in grams.items()}
    pairs = [(a, b) for a, b in combinations(slots, 2) if slots[a] == slots[b]]
    expect = len(list(combinations(slots, 2)))
    for p in pr:
        expect /= p
    print(f'  {k} 个头（质数 {pr}）：每个头都撞上的 n-gram 对 {len(pairs)} 个（随机哈希的期望约 {expect:.2f}）',
          ' '.join(''.join(a) + '=' + ''.join(b) for a, b in pairs))
sel = ('四大', '发明')
print('  “四大发明”在各头的行号:', [grams[sel] % p for p in PRIMES])
print()

# ── 3. 不哈希、给每个可能的 n-gram 单独一行，表要多大 ─────────────
V = 99_092   # 压缩后的词表（config 的 engram_compressed_vocab_size）
for n in (2, 3, 4):
    print(f'{n}-gram 的可能组合 {V}^{n} = {V**n:.2e} 种，每行 256 维就是 {V**n*256:.2e} 个参数')
