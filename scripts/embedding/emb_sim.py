#!/usr/bin/env python3
"""Embedding 页的实测数字：Qwen3-0.6B-Base 的输入 Embedding 表里，几组词之间的余弦相似度和最近邻。

只用标准库 + numpy。只下载 model.safetensors 里 model.embed_tokens.weight 那一段（约 311 MB，BF16），
不下载整个模型。tokenizer 用 tokenizers 库（只用来把词变成编号；没有也能用 tokenizer.json 的 vocab 查）。

  python3 emb_sim.py download <目录>   # 下载 Embedding 表到 <目录>/embed.bin
  python3 emb_sim.py stats <目录>      # 算相似度矩阵、最近邻、随机对的平均余弦、随机初始化的对照
  python3 emb_sim.py unused <目录>     # 从来不会被读到的行：和填充行逐位相同的有多少行、是哪些 token
  python3 emb_sim.py export <目录>     # 导出交互图 EmbedTable.svelte 用的 embed-table.json
TOKENIZER 环境变量指向 Qwen3-0.6B-Base 的 tokenizer.json（不设就用 HF 缓存里 Qwen3-0.6B 的，普通词条相同）。

镜像：默认 https://hf-mirror.com，可用环境变量 HF_ENDPOINT 改成 https://huggingface.co。
"""
import json, os, struct, subprocess, sys
import numpy as np

REPO = "Qwen/Qwen3-0.6B-Base"
EP = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
URL = f"{EP}/{REPO}/resolve/main/model.safetensors"
WORDS = ["猫", "狗", "兔", "书", "纸", "笔", "北京", "上海", "苹果", "香蕉", "红色", "蓝色"]


def rng(a, b):
    r = subprocess.run(["curl", "-sL", "--max-time", "600", "-r", f"{a}-{b}", URL], capture_output=True)
    return r.stdout


def download(d):
    n = struct.unpack("<Q", rng(0, 7)[:8])[0]
    head = json.loads(rng(8, 8 + n - 1)[:n])
    t = head["model.embed_tokens.weight"]
    s, e = t["data_offsets"]
    a, b = 8 + n + s, 8 + n + e - 1
    json.dump({"shape": t["shape"], "dtype": t["dtype"], "tied_lm_head": "lm_head.weight" not in head}, open(f"{d}/embed.json", "w"))
    out = f"{d}/embed.bin"
    total = b - a + 1
    for _ in range(100):
        size = os.path.getsize(out) if os.path.exists(out) else 0
        if size >= total:
            break
        chunk = rng(a + size, b)
        if len(chunk) > 1000:
            open(out, "ab").write(chunk)
    print("下载完成", os.path.getsize(out), "/", total, "字节；", open(f"{d}/embed.json").read())


def load(d):
    meta = json.load(open(f"{d}/embed.json"))
    a = np.fromfile(f"{d}/embed.bin", dtype=np.uint16).reshape(meta["shape"])
    return (a.astype(np.uint32) << 16).view(np.float32)  # BF16 -> float32


def ids_of(words):
    from tokenizers import Tokenizer
    import glob
    p = os.environ.get("TOKENIZER") or sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/*/tokenizer.json")))[0]
    tk = Tokenizer.from_file(p)
    out = []
    for w in words:
        ids = tk.encode(w).ids
        assert len(ids) == 1, (w, ids)
        out.append(ids[0])
    return tk, out


def stats(d):
    E = load(d)
    V = 151643  # tokenizer 里真正有的词条；后面的行没有对应 token
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    tk, ids = ids_of(WORDS)
    S = En[ids] @ En[ids].T
    print("相似度矩阵（行列顺序同 WORDS）：")
    print(json.dumps([[round(float(x), 3) for x in r] for r in S], ensure_ascii=False))
    g = np.random.default_rng(0)
    sel = g.integers(0, V, 4000)
    sub = En[sel]
    m = sub @ sub.T
    off = m[~np.eye(len(sel), dtype=bool)]
    print("随机 4000 个词两两之间的平均余弦 %.3f" % off.mean())
    nb = {}
    for w, i in zip(WORDS, ids):
        sims = En[:V] @ En[i]
        top = []
        for j in np.argsort(-sims)[1:40]:
            s = tk.decode([int(j)])
            if s.strip() and "�" not in s:
                top.append([s, round(float(sims[j]), 2)])
            if len(top) == 5:
                break
        nb[w] = top
    print("全词表最近邻：", json.dumps(nb, ensure_ascii=False))
    # 对照：同样形状的随机初始化（正态，1024 维），两两余弦的分布
    R = g.standard_normal((len(WORDS), E.shape[1])).astype(np.float32)
    Rn = R / np.linalg.norm(R, axis=1, keepdims=True)
    print("随机初始化（标准正态，示意）：", json.dumps([[round(float(x), 3) for x in r] for r in Rn @ Rn.T]))
    print("理论上 1024 维随机方向的余弦标准差约 1/sqrt(1024) = %.3f" % (1 / np.sqrt(E.shape[1])))
    print("行向量范数：中位数 %.3f" % np.median(np.linalg.norm(E[:V], axis=1)))


def unused(d):
    """词表里永远不会被读到的行。vocab_size 151,936 > 实际词条：最后一个特殊 token 之后的行没有对应任何 token
    （Base 分词器 22 个特殊 token，最后是 151,664 号，后面 271 行；对话版 26 个，后面 267 行）。
    tokenizer 的 normalizer 是 NFC，CJK 兼容表意字（U+F900–U+FAFF）会先被换成标准汉字，对应的 token 也切不出来。
    口径以 TOKENIZER 指向的分词器为准，本页用 Qwen3-0.6B-Base 的。"""
    import unicodedata
    E = load(d)
    pad = E[151700]
    same = np.where(np.abs(E - pad).max(1) == 0)[0]
    tk, _ = ids_of([])
    n_tok = tk.get_vocab_size(with_added_tokens=True)  # 普通词条 + 特殊 token，编号 0..n_tok-1
    filler = np.arange(n_tok, E.shape[0])
    print("和第 151700 行（填充行）逐位相同的行：%d 行" % len(same))
    print("  没有对应 token 的填充行（编号 >= %d）共 %d 行，其中相同 %d 行；不相同的：%s" % (
        n_tok, len(filler), np.isin(filler, same).sum(), filler[~np.isin(filler, same)].tolist()))
    print("  特殊 token（编号 151643..%d）%d 个，其中相同 %d 个" % (n_tok - 1, n_tok - 151643, ((same >= 151643) & (same < n_tok)).sum()))
    print("  普通词条（编号 < 151643）相同 %d 行：" % (same < 151643).sum())
    for i in same[same < 151643]:
        s_ = tk.decode([int(i)])
        print("  %d %r U+%04X → NFC 后是 U+%04X" % (i, s_, ord(s_), ord(unicodedata.normalize("NFC", s_))))
    nrm = np.linalg.norm(E, axis=1)
    mu = E[:151643].mean(0)
    print("填充行长度 %.3f；普通词条长度中位数 %.3f；填充行和全表平均方向的余弦 %.2f" % (
        nrm[151700], np.median(nrm[:151643]), pad @ mu / np.linalg.norm(pad) / np.linalg.norm(mu)))


def export(d):
    E = load(d)
    V = 151643
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    tk, ids = ids_of(WORDS)
    S = En[ids] @ En[ids].T
    g = np.random.default_rng(0)
    sel = g.integers(0, V, 4000)
    m = En[sel] @ En[sel].T
    rnd_mean = float(m[~np.eye(len(sel), dtype=bool)].mean())
    R = g.standard_normal((len(WORDS), E.shape[1])).astype(np.float32)
    Rn = R / np.linalg.norm(R, axis=1, keepdims=True)
    nb = []
    for i in ids:
        sims = En[:V] @ En[i]
        top = []
        for j in np.argsort(-sims)[1:60]:
            s_ = tk.decode([int(j)])
            if s_.strip() and "�" not in s_:
                top.append([s_, round(float(sims[j]), 2)])
            if len(top) == 5:
                break
        nb.append(top)
    out = {"words": WORDS, "groups": [0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4],
           "trained": [[round(float(x), 3) for x in r] for r in S],
           "random": [[round(float(x), 3) for x in r] for r in Rn @ Rn.T],
           "neighbors": nb, "randomPairMean": round(rnd_mean, 3), "dim": int(E.shape[1])}
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../src/components/widgets/embed-table.json")
    json.dump(out, open(path, "w"), ensure_ascii=False, separators=(",", ":"))
    print("写入", os.path.normpath(path), os.path.getsize(path), "字节")


if __name__ == "__main__":
    {"download": download, "stats": stats, "unused": unused, "export": export}[sys.argv[1]](sys.argv[2])
