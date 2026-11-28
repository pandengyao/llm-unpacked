"""从各模型在 Hugging Face 上的 config.json 推出每一层用的是哪种注意力，写到 src/data/layer-patterns.json。

用法（在仓库根目录）：python3 -I scripts/fetch_layer_patterns.py
只用标准库，不需要装依赖。规则写在每个函数里，并注明依据的字段。

可选环境变量 HFCFG_DIR：设了就不联网，从 $HFCFG_DIR/{org}_{repo}.json 读 config（文件名里的 / 换成 _）。
某个模型的文件不存在时，保留 layer-patterns.json 里它已有的值，不删。
"""
import json
import os
import pathlib
import urllib.request

OUT = pathlib.Path(__file__).resolve().parent.parent / "src" / "data" / "layer-patterns.json"


HFCFG_DIR = os.environ.get("HFCFG_DIR")


def config(repo: str) -> dict:
    if HFCFG_DIR:
        f = pathlib.Path(HFCFG_DIR) / (repo.replace("/", "_") + ".json")
        if not f.is_file():
            raise FileNotFoundError(f)
        c = json.loads(f.read_text(encoding="utf-8"))
        return c.get("text_config", c)
    url = f"https://huggingface.co/{repo}/resolve/main/config.json"
    with urllib.request.urlopen(url, timeout=30) as r:
        c = json.load(r)
    return c.get("text_config", c)


def uniform(repo: str, part: str) -> list[str]:
    return [part] * config(repo)["num_hidden_layers"]


def qwen_hybrid(repo: str) -> list[str]:
    # Qwen3-Next / Qwen3.5：有 layer_types 就直接用；否则按 full_attention_interval，每 N 层的最后一层是标准注意力。
    c = config(repo)
    if c.get("layer_types"):
        return ["gqa" if t == "full_attention" else "gated-deltanet" for t in c["layer_types"]]
    n, k = c["num_hidden_layers"], c["full_attention_interval"]
    return ["gqa" if (i + 1) % k == 0 else "gated-deltanet" for i in range(n)]


def kimi_linear(repo: str) -> list[str]:
    # linear_attn_config.full_attn_layers / kda_layers 是从 1 开始的层号。
    c = config(repo)
    la = c["linear_attn_config"]
    full = set(la["full_attn_layers"])
    return ["mla" if i + 1 in full else "kda" for i in range(c["num_hidden_layers"])]


def deepseek_v4(repo: str) -> list[str]:
    # compress_ratios 的前 num_hidden_layers 项对应主干层，后面的属于 MTP。
    # 官方 inference/model.py：ratio == 4 时带索引器（CSA），128 时不挑选（HCA），0 时只有滑动窗口。
    c = config(repo)
    names = {0: "swa", 4: "csa", 128: "hca"}
    return [names[r] for r in c["compress_ratios"][: c["num_hidden_layers"]]]


def layer_types(repo: str, names: dict[str, str]) -> list[str]:
    # 新一代 config 大多直接给 layer_types（sliding_attention / full_attention / linear_attention / deepseek_sparse_attention）
    return [names[t] for t in config(repo)["layer_types"]]


def inkling(repo: str) -> list[str]:
    # Inkling 2：local_layer_ids（从 0 数）是 1024 窗口的滑动窗口层，其余是全局层
    c = config(repo)
    local = set(c["local_layer_ids"])
    return ["swa" if i in local else "gqa" for i in range(c["num_hidden_layers"])]


def kimi_k3(repo: str) -> list[str]:
    # Kimi K3.1：linear_attn_config.kda_layers 和 dsa_config.dsa_layers 都是从 1 开始的层号
    c = config(repo)
    kda = set(c["linear_attn_config"]["kda_layers"])
    return ["kda" if i + 1 in kda else "dsa" for i in range(c["num_hidden_layers"])]


def deepseek_v41(repo: str) -> list[str]:
    # V4.1-Flash（据官方 inference/model.py）：compress_ratios 是压缩比，0 = 只有滑动窗口，r = r 个 token 压成 1 条
    # （编码器第 3–20 层是 2，解码器第 21–40 层是 1，即不压缩）。
    # 三种 CSA2 模式由两张层号表决定（从 0 数）：
    #   Full：同时在 kv_source_layer_ids 和 index_source_layer_ids 里，自己算 KV 和索引
    #   Reindex：只在 index_source_layer_ids 里，借别层的 KV、自己挑
    #   Reuse：两张表都不在，KV 和挑选结果都借
    c = config(repo)
    kv, ix = set(c["kv_source_layer_ids"]), set(c["index_source_layer_ids"])
    out = []
    for i, r in enumerate(c["compress_ratios"][: c["num_hidden_layers"]]):
        if r == 0: out.append("swa")
        elif i in kv and i in ix: out.append("csa2-full")
        elif i in ix: out.append("csa2-reindex")
        else: out.append("csa2-reuse")
    return out


def qwen_flash_next(repo: str) -> list[str]:
    # Qwen3.8-Flash-Next：README 写 12 × (3 × Gated DeltaNet → 1 × Qwen Sparse Attention)。
    # config 里仍叫 full_attention，但带索引器（indexer_budget、indexer_compress_ratio），是按块挑选的稀疏注意力。
    return ["qsa" if t == "full_attention" else "gated-deltanet" for t in config(repo)["layer_types"]]


def nemotron_h(repo: str) -> list[str]:
    # Nemotron-H：layers_block_type 列出每个块是 mamba / attention / moe。
    # 层条带只画处理前文的那一步，所以去掉只有 MoE 的块：mamba（Mamba-2 状态空间层）和 attention（GQA）按顺序排。
    return [{"mamba": "mamba", "attention": "gqa"}[t] for t in config(repo)["layers_block_type"] if t != "moe"]


def minimax_m3(repo: str) -> list[str]:
    # MiniMax-M3：sparse_attention_config.sparse_attention_freq 每层一项，1 = 按块稀疏（每 sparse_block_size 个 token 一块，
    # 挑 sparse_topk_blocks 块），0 = 普通 GQA。M3.1-Flash 60 项全是 1。
    c = config(repo)
    freq = c["sparse_attention_config"]["sparse_attention_freq"][: c["num_hidden_layers"]]
    return ["block-sparse" if f else "gqa" for f in freq]


def mimo_v2(repo: str) -> list[str]:
    # MiMo-V2：hybrid_layer_pattern 每层一项，1 = 滑动窗口（sliding_window），0 = 全局注意力。
    c = config(repo)
    return ["swa" if t else "gqa" for t in c["hybrid_layer_pattern"][: c["num_hidden_layers"]]]


def step5(repo: str) -> list[str]:
    # Step-5：layer_types 有 95 项，前 num_hidden_layers（92）项是主干，后 3 项属于 MTP（num_nextn_predict_layers）。
    # sparse_config.apply_to_layer_types = ["full_attention"]，attention_impl = "sparse_gqa"：全局层都走压缩稀疏的 GQA。
    c = config(repo)
    assert c["sparse_config"]["apply_to_layer_types"] == ["full_attention"]
    names = {"sliding_attention": "swa", "full_attention": "sparse-gqa"}
    return [names[t] for t in c["layer_types"][: c["num_hidden_layers"]]]


def ernie55(repo: str) -> list[str]:
    # ERNIE 5.5：compress_ratios 每层一项。128 = 每 128 个 token 压成 1 条、全部参与计算（同 DeepSeek V4 的 HCA）。
    # -2 的含义 config 没写；hybrid_mla_attention = "mqa_dsa" 且有 hybrid_mla_* 一组 MLA 参数，推定这 6 层是 MLA 上的 DSA。
    c = config(repo)
    names = {128: "hca", -2: "dsa"}
    return [names[r] for r in c["compress_ratios"][: c["num_hidden_layers"]]]


MODELS = {
    "qwen3-0.6b": lambda: uniform("Qwen/Qwen3-0.6B-Base", "gqa"),
    "qwen3.8-27b": lambda: qwen_hybrid("Qwen/Qwen3.8-27B"),
    "qwen3.8-flash-next": lambda: qwen_flash_next("Qwen/Qwen3.8-Flash-Next"),
    "deepseek-v3": lambda: uniform("deepseek-ai/DeepSeek-V3", "mla"),
    "deepseek-v3.2": lambda: uniform("deepseek-ai/DeepSeek-V3.2", "dsa"),
    "deepseek-v4-pro": lambda: deepseek_v4("deepseek-ai/DeepSeek-V4-Pro-0813"),
    "deepseek-v4.1-flash": lambda: deepseek_v41("deepseek-ai/DeepSeek-V4.1-Flash"),
    "kimi-k3.1-pro": lambda: kimi_k3("moonshotai/Kimi-K3.1-Pro"),
    # GLM 的 linear_attn_config.kda_layers 从 0 数（Kimi 的从 1 数），这里用 layer_types，不受影响
    "glm-5.3-flash": lambda: layer_types("zai-org/GLM-5.3-Flash", {"linear_attention": "kda", "deepseek_sparse_attention": "dsa"}),
    "inkling-2-mini": lambda: inkling("thinkingmachines/Inkling-2-Mini"),
    "gpt-oss-120b": lambda: layer_types("openai/gpt-oss-120b", {"sliding_attention": "swa", "full_attention": "gqa"}),
    "gemma-4-31b": lambda: layer_types("google/gemma-4-31B", {"sliding_attention": "swa", "full_attention": "gqa"}),
    # Mistral Large 4：layer_types 72 项都是 indexed_attention（MLA 上的 DSA，index_topk、index_head_dim）
    "mistral-large-4": lambda: layer_types("mistralai/Mistral-Large-4-1T-A52B", {"indexed_attention": "dsa"}),
    "nemotron-3-ultra": lambda: nemotron_h("nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16"),
    "minimax-m3.1-flash": lambda: minimax_m3("MiniMaxAI/MiniMax-M3.1-Flash"),
    "mimo-v2.6-pro": lambda: mimo_v2("XiaomiMiMo/MiMo-V2.6-Pro-RL"),
    # GLM-5.3 的 config 没有 layer_types；architectures 是 GlmMoeDsaForCausalLM，每层都有 kv_lora_rank 和 index_topk，即每层 MLA + DSA
    "glm-5.3": lambda: uniform("zai-org/GLM-5.3", "dsa"),
    "step-5-preview": lambda: step5("stepfun-ai/Step-5-Preview"),
    # Hy4：layer_types 78 项都是 deepseek_sparse_attention
    "hy4": lambda: layer_types("tencent/Hy4", {"deepseek_sparse_attention": "dsa"}),
    "ernie-5.5-flash-preview": lambda: ernie55("baidu/ERNIE-5.5-Flash-Preview"),
}


def main() -> None:
    old = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    out = {}
    for mid, fn in MODELS.items():
        try:
            layers = fn()
        except FileNotFoundError as e:
            if mid in old:
                out[mid] = old[mid]
                print(f"{mid:22} 本地没有 config（{e.args[0]}），保留已有的 {len(old[mid])} 层")
            else:
                print(f"{mid:22} 本地没有 config（{e.args[0]}），跳过")
            continue
        out[mid] = layers
        counts = {p: layers.count(p) for p in dict.fromkeys(layers)}
        print(f"{mid:22} {len(layers):3} 层  {counts}")
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("已写入", OUT)


if __name__ == "__main__":
    main()
