#!/usr/bin/env python3
"""量 tokenizer 页用到的几个数，并把交互图要用的合并序列导出成 JSON。

只用标准库。tokenizer.json 从 Hugging Face 下载（Qwen/Qwen3-0.6B 的 tokenizer，与 Qwen3-0.6B-Base 同一份）：
  curl -sL https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/tokenizer.json -o tokenizer.json
  python3 bpe_ladder.py tokenizer.json

做的事：
1. 复现字节级 BPE（从字节开始，每次合并 rank 最小的相邻对），和 tokenizers 库的切分逐字符比对；
2. 把示例句子的合并阶梯导出成 src/components/widgets 里 TokenBpe.svelte 用的数据（合并规则只取这句用得到的）；
3. 统计汉字平均几个 token（语料是 corpus_count.py 存下的快照 corpus-zh.txt，先跑一次 corpus_count.py）、
   GB2312 一级、二级字库里有多少字要拆成 2 个 token。
"""
import glob
import json
import os
import re
import sys
from collections import Counter


def bytes_to_unicode():
    # GPT-2 的字节→可见字符映射，Qwen 的 tokenizer.json 用的是同一套
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


B2U = bytes_to_unicode()
U2B = {v: k for k, v in B2U.items()}


def load(path):
    d = json.load(open(path))
    merges = [tuple(m) for m in d["model"]["merges"]]
    rank = {p: i for i, p in enumerate(merges)}
    vocab = d["model"]["vocab"]
    return rank, vocab, len(merges)


def bpe(syms, rank):
    """反复合并 rank 最小的相邻对，直到没有可合并的。返回每一步的 rank。"""
    syms = list(syms)
    steps = []
    while True:
        best = None
        for i in range(len(syms) - 1):
            r = rank.get((syms[i], syms[i + 1]))
            if r is not None and (best is None or r < best[0]):
                best = (r, i)
        if best is None:
            return syms, steps
        r, i = best
        steps.append(r)
        syms[i:i + 2] = [syms[i] + syms[i + 1]]


def to_syms(s):
    return [B2U[b] for b in s.encode("utf-8")]


def show(sym):
    raw = bytes(U2B[c] for c in sym)
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return "⟨%s⟩" % raw.hex()


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/*/tokenizer.json")))[0]
    rank, vocab, n_merges = load(path)
    print("词表 %d 个（含 256 个字节打底 + %d 次合并），合并表 %d 条" % (len(vocab), len(vocab) - 256, n_merges))

    # 1. 和 tokenizers 库比对
    try:
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(path)
        for s in ["大语言模型把文字切成 token，再查表变成向量", "注意力机制", "中华人民共和国", "antidisestablishmentarianism"]:
            mine = [bytes(U2B[c] for c in t).decode("utf-8", "replace") for t in bpe(to_syms(s), rank)[0]]
            theirs = [tk.decoder.decode([x]) for x in tk.encode(s).tokens]
            assert mine == theirs, (s, mine, theirs)
        print("字节级 BPE 复现与 tokenizers 库一致")
    except ImportError:
        print("没装 tokenizers 库，跳过比对")

    # 2. 导出交互图数据
    S = "大语言模型把文字切成 token，再查表变成向量"
    syms, steps = bpe(to_syms(S), rank)
    used = {}


    def collect(syms):
        used_local = {}
        syms = list(syms)
        while True:
            best = None
            for i in range(len(syms) - 1):
                r = rank.get((syms[i], syms[i + 1]))
                if r is not None and (best is None or r < best[0]):
                    best = (r, i)
            if best is None:
                return used_local
            r, i = best
            used_local[r] = (syms[i], syms[i + 1])
            syms[i:i + 2] = [syms[i] + syms[i + 1]]

    used = collect(to_syms(S))
    hexify = lambda t: ''.join(f"{U2B[c]:02x}" for c in t)
    data = {
        "text": S,
        "merges": sorted([[hexify(v[0]), hexify(v[1]), k] for k, v in used.items()]),
        "nMerges": n_merges,
    }
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "components", "widgets", "token-bpe.json")
    json.dump(data, open(out, "w"), ensure_ascii=False, separators=(",", ":"))
    print("导出 %d 条合并规则到 %s（%d 字节）" % (len(used), out, len(open(out).read())))
    print("这句在完整词表下切成 %d 个 token：" % len(syms), [show(t) for t in syms])
    print("合并步数 %d，rank 从 %d 到 %d" % (len(steps), min(steps), max(steps)))

    # 3. 汉字统计
    # 语料读 corpus_count.py 存下的快照（仓库会继续加页面，快照让数字可复现）
    snap = os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpus-zh.txt")
    cjk = open(snap, encoding="utf-8").read()
    n_tok = len(bpe(to_syms(cjk), rank)[0])
    print("仓库中文正文 %d 个汉字，连起来一共 %d 个 token，平均每字 %.2f 个" % (len(cjk), n_tok, n_tok / len(cjk)))

    for label, lo, hi in [("GB2312 一级字库", 0xB0, 0xD8), ("GB2312 二级字库", 0xD8, 0xF8)]:
        chars = []
        for a in range(lo, hi):
            for b in range(0xA1, 0xFF):
                try:
                    chars.append(bytes([a, b]).decode("gb2312"))
                except UnicodeDecodeError:
                    pass
        dist = Counter(len(bpe(to_syms(ch), rank)[0]) for ch in chars)
        print("%s %d 字单独切：%s" % (label, len(chars), dict(sorted(dist.items()))))


if __name__ == "__main__":
    main()
