# 新零件和新子页面：调研

> 2026-11-25，多轮优化第 5 轮的调研环节。四个候选零件的“这一页要回答的问题”、五个检验要点、插图画法；两模型对比页和零件谱系时间线的设计；其他子页面的排序。每条结论附论文 arXiv 号、模型 README 或 config 字段。

I found papers for all four candidate parts and checked them against the model configs, READMEs and weight files. Three of the four are worth adding now. Loop layers can wait until a second loop model joins the site. I didn't modify the repository or write any files. A subagent visited the comparison sites and I spot-checked its findings. The downloaded sources are in `/tmp/r5/` and `/tmp/cmpres/`.

## Task 1: the four new parts

### Overview

| Part | Add it? | Site models (of 12) that use it | Family | Priority |
|---|---|---|---|---|
| Gated attention and attention sink | Add, as one page | 7: gate in Qwen3.8-27B, Qwen3.8-Flash-Next, Kimi K3.1 Pro, Inkling; sink in gpt-oss, V4-Pro, V4.1, Inkling | Attention, "basics" segment, after √d scaling | 1 |
| Wider residual stream (HC / mHC / iHC / Gated Residual) | Add | 4: V4-Pro, V4.1, GLM-5.3-Flash, Qwen3.8-Flash-Next | Residual and normalization | 2 |
| N-gram embedding (Engram) | Add | 2: V4.1, Qwen3.8-Flash-Next | **FFN, not input** (reason in 1.4) | 3 |
| Loop layers | Add later | 1: Inkling (trending #1) | Residual and normalization, renamed "residual and depth" | 4 |

Usage counts come from config fields and weight names: `attn_output_gate`, `output_gate_type`, `mla_use_output_gate`, `self_attn.sinks`, `attn_sink`, `hc_mult`, `hc_count`, `engram_*`, `ngram_*`, `loop_config`. For Inkling the gate and sink come from weight names, not config fields.

### 1.1 Gated attention and attention sink

**Card question options**
- A (recommended): "Llama-2-13B with only the most recent 1,020 tokens kept: perplexity rises from 5.4 to 5,158. Keep the first 4 tokens as well and it drops back to 5.4. What is in those 4 tokens?" Source: StreamingLLM 2309.17453, Table 1.
- B: "In the Qwen team's baseline model, 46.7% of the attention in each layer, on average, lands on the first token. After multiplying the output by a gate between 0 and 1, it is 4.8%. Why does the first token get so much?" Source: 2505.06708, Fig. 2.

**Five checks**

| Check | Key points | Source |
|---|---|---|
| 1 Problem it solves | Softmax weights must sum to 1. When a query has nothing worth fetching, the leftover weight has to go somewhere. The first tokens are visible to every later token, so they become the dumping ground. It is their position that matters, not their content: replacing the first 4 tokens with "\n" still brings perplexity back to 5.60. | 2309.17453 §1, §3.1, Table 1 |
| 2 What breaks without it | Without sink tokens: Llama-2-7B window attention 0+4096 gives perplexity 3,359.95; 4+4092 gives 9.59. Without the gate, the first token's share goes from 4.8% back to 46.7%, the peak per-layer hidden activation goes from 94 to 1,053, and MMLU drops from 60.82 to 58.79. After YaRN extension to 128K, RULER is 31.65 without the gate vs 58.82 with it. | 2309.17453 Table 2; 2505.06708 Tables 4, 5 |
| 3 Why this form | **Sinks** come in several forms. Keep the first 4 tokens (inference only). Add a dedicated learnable token in pretraining. Add 1 to the denominator (off-by-one), which only partly works. A learnable bias per head in the denominator is what gpt-oss does: "enables the attention mechanism to pay no attention to any tokens". Its weights have a `sinks` vector of 64 per layer, one per head. **Gate position**: the best spot is right after SDPA (G1). After W_O (G5) does nothing, because it adds no nonlinearity between W_V and W_O. Per-head gates beat shared gates: first-token share 0.048 vs 0.301. A non-sparse gate (range 0.5–1) brings the first-token share back to 0.451. Both mechanisms let a head look at nothing. The sink adds an exit before normalization; the gate scales the output down after it. | 2309.17453 §3.3, Table 3; 2508.10925 §2.2; gpt-oss-120b weight index; 2505.06708 §4.1–4.3 |
| 4 New situation | "Each gpt-oss head has a learnable number in the denominator. Do its sliding-window layers still need to keep the first tokens?" The model card says the bias lets a head attend to nothing, and the bias does not sit in the KV cache, so it is never evicted. This is my inference from the card; no paper tests it directly. A second question: "What happens if you move the gate after W_O?" Answer: no effect. | 2508.10925 §2.2; 2505.06708 §4.1 |
| 5 Links to other parts | **SWA:** gpt-oss, V4 and Hy4-flash all pair sliding windows with a sink. **YaRN / long context:** see the RULER numbers in check 2. **QK-Norm and √d scaling:** they also control the size of attention values; Qwen uses QK-Norm and the gate together. **Gated DeltaNet:** the Qwen hybrid is Gated DeltaNet plus Gated Attention. **Quantization:** StreamingLLM ties sinks to quantization outliers. | Same as above; Qwen3.8-27B README "Hidden Layout" |

Costs: the gate adds under 2% wall-clock time (2505.06708 §3.1). For the sink, gpt-oss adds 64 × 36 numbers in total. Neither changes the KV cache.

**Figure:** two 5×5 causal attention matrices side by side, drawn the same way as the SWA, DSA and NoPE figures.
- Left: the first column is fully dark.
- Right: an extra dashed column on the left labelled "sink"; the dark cells have moved there and the first column is back to normal.
- The main element is the dark column moving from "first token" to "sink".
- Weights use `--fig-ink` at varying opacity. No failure red: dumping weight on the first token is the model's own workaround, not an error.
- The gate is not in the thumbnail; it goes into the page's interactive figure.

### 1.2 Wider residual stream

**Card question options**
- A (recommended): "In DeepSeek's 27B experiment, letting 4 residual streams mix freely blew the signal up about 3,000-fold across the layers. mHC only forces every row and column of the mixing matrix to sum to 1. Why is that enough?" Source: 2512.24880 §3.1, §5.4 (peak about 1.6 after the constraint).
- B: "Attention and FFN stay exactly as wide; only the residual stream goes from 1 lane to 4. Compute rises 0.2%. Why not just make the hidden dimension 4 times wider?" Source: 2409.19606 Table 8 (OLMo-1B DHC×4: +0.200% FLOPs).

**Five checks**

| Check | Key points | Source |
|---|---|---|
| 1 Problem it solves | Pre-Norm makes deep layers' representations collapse (adjacent layers become very similar). Post-Norm brings back vanishing gradients; the HC paper calls this a seesaw. The residual stream's width equals the hidden size, so widening it means widening every layer and paying for the compute. HC separates the two: the stream is n lanes wide, but each layer still reads and writes one lane's width. | 2409.19606 §1, Fig. 3; 2512.24880 §3 |
| 2 What breaks without it | n=1 is worse than the baseline (V2 loss 2.819 vs 2.811). n=4 gives 2.781, and n=8 adds almost nothing. On the 27B MoE, BBH goes 43.8 → 51.0 with mHC. | 2409.19606 Table 1; 2512.24880 Table 4 |
| 3 Why this form | There are three maps: read (1×n), write (1×n) and mix (n×n). The mixing matrix brings most of the gain (−0.022 of −0.027). Left unconstrained, the product of mixing matrices across layers drifts away from identity and the gain peaks around 3,000. Making each matrix doubly stochastic (non-negative, rows and columns sum to 1) bounds the norm by 1 and keeps the property under multiplication; at n=1 it reduces to the ordinary residual. This uses 20 Sinkhorn iterations, which matches `hc_sinkhorn_iters` = 20 in the configs. **The form is still contested.** SimpleHC drops the mixing and matches mHC. Qwen's Gated Residual has no mixing matrix either. Hy4-flash's "identity HC" also has none (see 1.5). | 2512.24880 Table 1, §4.1–4.2; 2611.05984 abstract; Qwen3.8-Flash-Next README |
| 4 New situation | "Qwen's Gated Residual has no mixing matrix; each lane just adds the sublayer output times its own scalar. Does it need a constraint to be stable?" It does not, because no matrices are multiplied across layers. A second question: "Will going from n=4 to 8 help?" Answer: barely. | Raschka gated-residuals page; 2409.19606 Table 1 |
| 5 Links to other parts | **Residual and normalization:** it evolves from these. **Engram:** each lane has its own key projection, and removing that hurts a lot. **Loop layers:** SenseNova uses 2-lane mHC inside its loop. **Attention Residuals (2603.15031):** Kimi and Inkling widen the residual path along depth instead of across lanes. | 2601.07372 §2.4, §6.2; SenseNova config `mhc` |

Costs: memory traffic grows roughly with n. Training time is 6.7% higher at n=4. V4.1's Single-Pass mHC halves activation traffic, from (4n+4)d to (2n+2)d. Sources: 2512.24880 Table 2 and §4.3; V4.1 technical report §2.4.1.

**Figure:** drawn as a left/right pair with the existing "residual and normalization" figure.
- Left: one purple lane with a sublayer box F branching off and adding back.
- Right: 4 parallel purple lanes; F reads from all 4 (lines converge) and writes back to all 4 (lines fan out).
- Between two layers: a 4×4 grid (H_res) in shades of ink, with a small "Σ=1" at the row end and column end (auxiliary label).
- The main element is the 4×4 grid. Purple is used only for the lanes.

### 1.3 Loop layers

**Card question options**
- A (recommended): "Inkling 2 Mini stores 24 layers of weights, but every token is computed through 48. Does that save memory or time?" Source: README §3. Answer: it saves weight memory, not compute. KV cache may grow too: SenseNova's code gives every loop pass its own cache slot.
- B: "Run the same layers a few more times and math gets better, while closed-book QA barely moves. Why does repetition help reasoning but not memory?" Source: 2502.17416 Table 3; Inkling blog.

**Five checks**

| Check | Key points | Source |
|---|---|---|
| 1 Problem it solves | Reasoning needs depth, not necessarily more parameters. One layer looped 12 times can solve addition. A k-layer model looped L times comes close to a kL-layer model. | 2502.17416 §2 |
| 2 What breaks without it | 12 layers × 2 passes vs 12 layers × 1: reasoning primitives 35.7 → 51.2, beating the 24-layer baseline (47.5); closed-book QA 8.2 → 9.3, still below the baseline's 11.2. Inkling's no-CoT time horizon is 16 s at 1 pass and 37 s at 3. A non-looped model would need more than 1.5× the training compute to match. | 2502.17416 Table 3; thinkingmachines.ai Inkling 2 Mini blog |
| 3 Why this form | **Why loop the middle layers:** the first and last layers translate between embeddings and internal representations. Looping the middle 12 beats looping the last 12 on 27 of 28 evals (compute-equivalent gain 1.51–1.91× vs 1.24–1.36×). **Fixed vs adaptive passes:** Inkling fixes 3, SenseNova fixes 2 (its code rejects variable counts), Ouro learns when to exit. **How passes connect:** SenseNova simply computes B(B(h)). Inkling passes a "message" between passes through Attention Residuals; its gate starts fully closed so training begins like a non-looped model. Only layers 6–17 have `controllers.*` weights. **Cost:** compute scales with the number of layer applications. SenseNova's code says "cache states are independent per visit": 8 physical full-attention layers become 14 KV caches. My estimate is 56 KiB per token in BF16, or 14 GiB at 256K. Ouro measured 4× the KV cache; reusing only the last pass's cache while decoding costs very little (GSM8K 78.92 → 78.85), but prefill cannot reuse it. | Inkling blog; Inkling and SenseNova configs; `modeling_sensenova_loop.py` lines 5 and 293; 2510.25741 Table 14 |
| 4 New situation | "Run Inkling's research variant at 10 passes when it was trained with at most 5. What happens?" Its no-CoT horizon stays flat after 3 passes, but N-hop lookup keeps improving up to 10. | Inkling blog |
| 5 Links to other parts | MoE, Engram and loops are three ways to decouple parameters from compute. **MoE:** many parameters, little compute per token. **Loops:** few parameters, more compute. **Engram:** parameters with almost no compute; its paper says Engram's shallow layers behave like deeper layers of the MoE model. Inkling uses MoE and loops together: 26.4B total, 3.4B active, 5.4B effective. **KV cache and wider residual:** see check 3. | 2601.07372 §6.1; Inkling README |

**Figure:**
- Left: 4 stacked layer blocks (first, two middle, last). A thick return arrow around the two middle blocks, labelled with an italic ×3.
- Right: the unrolled version as 8 thin bars; the middle 6 share the same fill to show they are the same weights.
- The main element is the return arrow. It uses residual purple, because what loops back is the residual stream's hidden state (SenseNova's README writes it as B(B(h))). Everything else is neutral.
- On the home diagram, add a `depth` slot to the "× N" label (`ModelDiagram.svelte` line 56 already includes the loop text) so it can be clicked.

### 1.4 N-gram embedding (Engram)

**Card question options**
- A (recommended): "DeepSeek-V4.1-Flash puts 196 billion parameters into lookup tables, and each token reads only 48 rows (12,288 numbers). Why not make all those parameters into experts?" Source: V4.1 technical report §2.4.2 (2 modules × 3 n-gram orders × 8 hash heads, 256 dimensions per row). The arithmetic is mine.
- B: "Switch Engram off at inference and TriviaQA keeps only 29% of its score, while reading comprehension (C3) keeps 93%. What is stored in the table?" Source: 2601.07372 §6.3.

**Five checks**

| Check | Key points | Source |
|---|---|---|
| 1 Problem it solves | Much of text is fixed local patterns: names, set phrases. A model without lookup rebuilds them layer by layer; resolving "Diana, Princess of Wales" takes about 6 layers. | 2601.07372 §1, Table 3 |
| 2 What breaks without it | At the same parameters and FLOPs, Engram-27B vs MoE-27B: MMLU +3.4, BBH +5.0, MATH +2.4, multi-query NIAH 84.2 → 97.0. Putting everything into MoE is not best: moving 20–25% of the sparse parameters into Engram is optimal (U-shaped curve, loss 1.7248 → 1.7109). | 2601.07372 abstract, §3.1 |
| 3 Why this form | **N-grams, not single tokens:** a single-token lookup is just the existing embedding table. **Hashing:** 8 heads per order, prime-sized tables to reduce collisions; V4.1 uses about 16M rows per head, Hy4-flash about 10.3M (I checked these are primes). **Tokenizer normalization:** NFKC and lowercasing shrink the vocabulary 23%; V4.1's code comment says " The", "the" and "THE" hash the same. **Context gate:** the current hidden state acts as the query; if the retrieved memory contradicts the context, the gate goes toward 0. **Placement:** not at the input. One attention layer first is needed for context; layer 2 is the best single position. **Serving:** addresses depend only on token ids, so lookups can be prefetched from CPU memory; a 100B table offloaded this way costs at most 2.8% throughput. | 2601.07372 §2.2–2.5, §6.2, §6.4; V4.1 technical report; `inference/engram.py` line 20 |
| 4 New situation | "What if Engram sits at layer 1, before any attention?" The gate has no context yet, and layer 1 does worse than layer 2. A second question: "'Apple' the phone and the fruit hit the same row. What then?" The gate suppresses the mismatch. | Same, §6.2, §2.3 |
| 5 Links to other parts | **Embedding:** same lookup mechanism; the paper keeps the ordinary input embedding unchanged. **MoE:** shares the same budget of inactive parameters. **Wider residual stream:** per-lane gates. **Loop layers:** Engram adds depth from the other side. | Same, Fig. 1, §2.4, §6.1 |

**Why FFN and not input (a correction to round 4):** the paper's Fig. 1 caption says Engram is applied only at specific layers, "leaving the standard input embedding and un-embedding module intact". Its parameter budget is traded directly against MoE experts (§3.1). Placing it in "input" would mislead readers about where it sits. Change the FFN family's question to "Processing at each position: what has to be computed, and what can simply be looked up".

**Figure:**
- Left: 4 token boxes "四 大 发 明" (the paper's §6.5 example, marked as illustrative), with a bracket over the last 3.
- Middle: an arrow into a tall table drawn the same way as the Embedding figure, with only 2–3 rows filled.
- Right: a purple residual line; the retrieved vector passes through a small σ circle (the gate) and adds in.
- The main element is "only a few rows lit".

### 1.5 Data changes and corrections

- **Hy4-flash's "identity HC" has no mixing matrix.** This is inferred from weight shapes, not code: `hc_base` has 8 entries (2n) and `hc_scale` has 2. V4.1 and GLM-5.3-Flash have 24 (n² + 2n) and 3. So at 4 lanes: V4, GLM and ERNIE mix with Sinkhorn; Hy4-flash and Qwen GR do not mix.
- **Inkling does use a gate and a sink.** This resolves an open item from round 4. Every layer has `attn.gate_attn` [3072, 2304] (24 heads × 128, per dimension) and `attn_sink_proj` [24, 2304]. The second suggests a sink logit computed per token, inferred from the shape only.
- **Hy4-flash Engram layers** are 1, 11, 21, 31 counting from 0 (README and weights). The config's [2, 12, 22, 32] counts from 1.
- `models.ts` is missing `residual` for Qwen3.8-Flash-Next (`hc_count` = 4, Gated Residual).
- "Which models use it" for the new parts should come from the `residual` and `loop` fields directly, so each relation is still written once.
- **Catalog layout:** with the new parts, attention has 13 cards, FFN 3 and residual 4, and the fixed 6-column layout leaves gaps. At 7 columns cards shrink from about 197 px to 167 px wide, and there are still gaps. The rows need to be laid out again from screenshots; this does not change which family each part belongs to.

## Task 2: two-model compare page

### How other sites do it

| Site | Choosing models | URL | Showing differences |
|---|---|---|---|
| Raschka gallery | Two dropdowns, or "Model A/B" buttons on each card; swap and clear buttons | `?compare=a,b` written back with `replaceState`; it also reads the old `?modelA=&modelB=` (`gallery.js` lines 754–761, 819–823) | Four lanes plus details. Identical rows merge into one grey "Shared" card; different rows split in two with a red "Different" badge. Equality is plain string comparison. Output is hidden entirely until two models are chosen. |
| Artificial Analysis | "Add release", up to 5 | Static page per pair (1,660 pair URLs in the sitemap I checked) | Transposed table; the best value per row in bold purple; an auto-generated summary sentence |
| llm-stats | Two large buttons with search, plus preset pairs | Static pair pages; reversed order gets a 308 redirect (1,830 pair URLs) | "Best" pill and "1.6x cheaper". The title "Which Is Better in 2026" is marketing-heavy, and its conclusions go beyond the data. |
| OpenRouter | `/compare/{a}/{b}`, supports more than two models | Path-based | Side by side only, no highlighting |

What to take: merge identical rows and split different ones, and auto-generate one summary sentence. What to avoid: winners and losers, red for "different", comparing text strings, a blank page before selection. Our "different" marker must not use the concept colors or failure red.

### Design for this site

- **URL:** one static page, `/llm-unpacked/compare/?a=deepseek-v3.2&b=deepseek-v4-pro`, with `replaceState` on change.
  - The 12 models' data is small enough to embed in the page. GitHub Pages ignores the query string, and `trailingSlash: 'always'` already gives `/compare/`.
  - No per-pair static pages for now. Each switch would reload the whole page, so the page could not explain what changed.
  - With no parameters or JavaScript, the page pre-renders a default pair, not a blank page.
  - An unknown model id falls back to the default with a note saying so.
- **Choosing models:**
  - Two comboboxes grouped like `archGroups`, with the publisher in small text, and a ⇄ swap button.
  - Below them, preset pairs, each with a one-line reason: V3 → V3.2, V3.2 → V4-Pro, Qwen3-0.6B → Qwen3.8-27B, gpt-oss → Gemma 4, Kimi K3.1 → GLM-5.3-Flash.
  - Presets live once in a data file. Add `basedOn?: string` to `Model` so model pages can link "compare with the previous version".
- **Aligning layer strips:** same scale, one layer = one width.
  - Layer count is itself a difference: 93 vs 45 layers should look twice as long.
  - Hovering layer i highlights the same index in the other model.
  - Draw a bracket over the repeating unit, worked out at build time (e.g. "1 MLA+DSA layer in every 4").
  - Loop models get a bracket over the looped range with "×3".
- **Highlighting differences:**
  - Compare by part id and numeric field, never by free text.
  - Same part, same numbers: one merged cell spanning both columns.
  - Same part, different numbers: the part merges, the numbers split, and the differing numbers are bold.
  - Different parts: two cells, each linked to its part page.
  - Differing rows get a dark-green dot on the left (an interface color, so brand use is fine).
  - A "show only differences" switch states how many identical rows it hid.
- **Explaining changes:** when B changes, the rows that changed fade in a light tint for 300 ms (respecting reduced motion). A live line says, for example, "B is now Kimi K3.1 Pro: 4 rows changed".

```
Popular models / Compare
[ A ▾ DeepSeek-V3.2 ]   ⇄   [ B ▾ DeepSeek-V4-Pro ]
Common pairs: V3→V3.2 · V3.2→V4-Pro · Qwen3-0.6B→Qwen3.8-27B · gpt-oss→Gemma 4

What changed (generated): attention went from "pick 2048 on MLA" to "window + compress distant tokens, then pick or read all";
KV heads 128 → 1; residual stream 1 lane → 4.

Attention per layer (same scale)
A ▕██████████████████████████████████████████████▏ 61 layers  MLA+DSA 61
B ▕▒░▒░▒░▒░▒░▒░▒░▒░▒░▒░▒░▒░▒░▒░▒░▒░▒░▒░▒░▒░▒░▒░▒░▒▏ 61 layers  CSA 30 · HCA 31
   └ repeating unit: CSA → HCA (2 layers)

                  DeepSeek-V3.2           DeepSeek-V4-Pro
● Attention       MLA + DSA               CSA / HCA + SWA + MQA     → part pages
● Heads / KV      128 / 128 (compressed)  128 / 1
● KV per token    (from KV calculator)    (from KV calculator)
  FFN             ─────────── MoE ───────────
● Experts         256 pick 8 + 1 shared   384 pick 6 + 1 shared
● Residual        1 lane                  4 lanes (mHC)            → wider residual stream
  Position        ──────── RoPE + YaRN ────────
[ ] Show only differences (hides 2 identical rows)        Sources: the two config.json files
```

The most telling row, KV per token, has to come from the KV calculator first (see task 4).

## Task 3: part lineage timeline

**Results from the current data:** I computed adoption by part with a script over `models.ts` (`released`) and `parts.ts` (`evolves_from`). There are only 6 `evolves_from` edges: mqa←mha, gqa←mqa, dsa←mla, csa←dsa, kda←gated-deltanet, moe←swiglu. Four of them are in attention.

**Problem:** `released` is the creation date of whichever repo the config came from, not when a part first appeared. A timeline built only from it would get "who used it first" wrong:
- **DSA:** the site shows V3.2 at 2025-12, but V3.2-Exp was published 2025-09-29.
- **mHC:** the site shows V4-Pro at 2026-08 (the 0813 repo), but V4 was published 2026-04-22.
- **KDA:** GLM-5.3-Flash (2026-08) would appear before Kimi, yet KDA debuted in Kimi Linear (2025-10-30).

All dates are Hugging Face `createdAt`.

**Fix:** add one `origin` field per part in `parts.ts`, written once: the paper (arXiv id and date) and the first open model (repo and date). The timeline is then that origin plus the site's models, generated automatically. The four new parts already have origins I verified:

| Part | Lineage |
|---|---|
| Wider residual stream | HC 2409.19606 (2024-09, ByteDance) → mHC 2512.24880 (2025-12) → V4 (2026-04) → GLM-5.3-Flash (2026-08) → V4.1 (2026-09) → ERNIE 5.5 (2026-10) |
| Gated attention and sink | Sink: 2309.17453 (2023-09) → gpt-oss (2025-08). Gate: 2505.06708 (2025-05) → Qwen3-Next (2025-09) |
| Loop layers | 1807.03819 (2018) → 2502.17416 (2025-02) → Ouro 2510.25741 (2025-10) → SenseNova-Loop Preview (2026-10-28) → Inkling (2026-11-17) |
| Engram | 2601.07372 (2026-01) → Qwen3.8-Flash-Next (2026-08) → V4.1 (2026-09) |

**Layout inside the part page,** in the "which models use it" section:

```
Who used it first, who followed
 paper         first open model     site models
 ○ 2024-09 HC   ● 2026-04 V4    ── ● 2026-08 GLM-5.3-Flash ── ● 2026-09 V4.1
 Predecessor: residual and normalization ◁                 (month axis, dots in neutral ink)
```

**Where it goes:** on the part pages first. Every part gets it at almost no cost, and it shows up exactly where readers need it. A standalone "how attention evolved" page (one row per part, lines for `evolves_from`) can wait until there are 20+ models. With 12 models it would be sparse.

## Task 4: other subpages, by value

| Rank | Page | Why | Depends on |
|---|---|---|---|
| 1 | KV cache problem page plus calculator | It is the top reader question (PLAN 2.1), and no Chinese page lets you change head count or compression size and watch KV size update (`chinese_web.md` line 154). Raschka's calculator counts sliding-window layers as keeping everything ("full-retention projection"); we have per-layer patterns and can do it correctly. It also supplies the compare page's key row and covers GQA, MLA, SWA, CSA, linear attention, FP4 KV and loop caches. | `layer-patterns.json` plus a per-token formula per layer type |
| 2 | Two-model compare page | It needs only data that already exists, and every model page can link into it. | Its KV row depends on rank 1 |
| 3 | Lineage timeline inside part pages | Cheap and shown where it is needed; needs the `origin` field. | Origin data |
| 4 | "Where the parameters go" (total, active, lookup, effective) | Model cards' numbers now confuse readers: Inkling 26.4B / 3.4B / 5.4B; V4.1 552B + 196B Engram, 8B prefill / 16B decode; Qwen Flash-Next 125B / 6B + 51B. Could start as a section of the compare page. | Many activated parameter counts are still unconfirmed (round 4) |
| 5 | "The life of one token" route page | `information_architecture.md` line 306 suggested it. Only 1 of 33 part pages is written (`attention-scaling.mdx`), so a list of links has nothing to link to yet. | 10+ written part pages |

Ranking principle: pages built from data deliver value now; pages that collect written content wait until there is content.

## Not found or not verified

- **Inkling:** no modeling code is published, so gate and sink behavior is inferred from weight names and shapes only. Whether its KV cache is per pass is unknown; there are `middle_cycle_cross_pass_*` parameters.
- **Hy4-flash** having no mixing matrix is inferred from shapes.
- **Qwen3.8-27B gate activation:** the config says `output_gate_type` = "swish", but Transformers' `modeling_qwen3_5.py` line 812 uses `sigmoid(gate)` and never reads that field.
- **Gate plus sink:** Hy4-flash, ERNIE and Inkling use both, while the Qwen paper says the gate alone removes the sink. I found no source explaining why they keep both; the page should not offer a reason.
- Per-layer numbers in the Qwen Fig. 2 were not extracted; only the averages (46.7% → 4.8%).
- Not checked this round: Gemma PLE, the Mixture-of-Recursions arXiv id, and the Ouro HTML version (I read the PDF).

## Summary

The three things most worth doing this round:

1. **Add three part cards: "gated attention and sink", "wider residual stream", "N-gram embedding".** 7, 4 and 2 of the site's 12 models use them. Each card's question, five checks and figure spec are ready above, all with paper or config sources. Engram goes in the FFN family, not input: its paper says the input embedding stays unchanged and its budget competes with MoE. Loop layers go in fourth.
2. **Build the KV cache problem page and calculator first.** It answers the top reader question, can count sliding windows, compression and loop caches correctly per layer (where Raschka's calculator cannot), and supplies the compare page's key number.
3. **Build the compare page as one static page with `?a=&b=`** and timelines inside part pages. Before that, add `origin` (paper and first open model) to `parts.ts`. Otherwise `released` gets the debut dates wrong for DSA, mHC and KDA.