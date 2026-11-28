#!/usr/bin/env python3
"""tokenizer 页的“平均每个汉字几个 token”。

语料：本仓库 src/content/topics/zh/*.mdx 去掉 frontmatter 后的全部汉字（U+4E00–U+9FFF），按文件名排序后连成一串。
仓库会继续加页面，所以第一次运行时把这串汉字存成 corpus-zh.txt（快照），之后都读快照，数字不会随仓库变。
  python3 corpus_count.py <Qwen3 tokenizer.json> <GPT-2 tokenizer.json>
tokenizer.json 来源：Hugging Face 的 Qwen/Qwen3-0.6B、openai-community/gpt2。
需要 tokenizers 库（只用来切分；bpe_ladder.py 已经验证过它和手写的字节级 BPE 逐字符一致）。
"""
import glob
import os
import re
import sys

from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
SNAP = os.path.join(HERE, "corpus-zh.txt")


def corpus():
    if os.path.exists(SNAP):
        return open(SNAP, encoding="utf-8").read()
    out = []
    for p in sorted(glob.glob(os.path.join(HERE, "../../src/content/topics/zh/*.mdx"))):
        txt = re.sub(r"^---.*?---", "", open(p, encoding="utf-8").read(), flags=re.S)
        out.append("".join(c for c in txt if "一" <= c <= "鿿"))
    s = "".join(out)
    open(SNAP, "w", encoding="utf-8").write(s)
    return s


def main():
    qwen, gpt2 = sys.argv[1], sys.argv[2]
    s = corpus()
    n = len(s)
    print("语料：%d 个汉字，UTF-8 %d 字节（%.1f KiB）" % (n, len(s.encode("utf-8")), len(s.encode("utf-8")) / 1024))
    print("  只用字节：%d 个 token，平均每字 %.2f" % (len(s.encode("utf-8")), len(s.encode("utf-8")) / n))
    for name, path in [("GPT-2", gpt2), ("Qwen3", qwen)]:
        t = Tokenizer.from_file(path)
        k = len(t.encode(s, add_special_tokens=False).ids)
        print("  %s（词表 %d）：%d 个 token，平均每字 %.2f" % (name, t.get_vocab_size(with_added_tokens=False), k, k / n))


if __name__ == "__main__":
    main()
