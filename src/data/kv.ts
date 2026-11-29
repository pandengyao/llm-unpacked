// KV cache 计算器的数据：每个模型每种层每个 token 存多少个数，依据配置和公开实现。
// 推导过程和每个字段的出处见 docs/research/kv-cache-per-model-2026-11.md（2026-11-26 核对）。
// 口径：一条序列；K、V 按 BF16（每个数 2 字节）；线性注意力的状态按 float32（4 字节）：Qwen 的 config 写明 mamba_ssm_dtype，GLM 在代码里转成 float32，Kimi 按同类实现推测；
// 不算模型权重、激活、MTP / DSpark 草稿层。
// “对照组”：同样层数、同样 query 头数和每头维度，每层都用普通 MHA（每个头各存一份 K、V，看全部前文）。

import { tone } from './tones';

export interface KvPart {
  label: string;
  color: string;
  per: number;              // 每个 token（或每一份状态）存多少个数
  n: (T: number) => number; // 长度为 T 时一共存几份
  width?: number;           // 固定精度的字节数，例如 FP32 状态、FP8 索引摘要
  fixed?: 'window' | 'state'; // 怎么增长：滑动窗口存满以后不再变大；'state' 从一开始就是固定大小
  // 存的是什么（和怎么增长分开）：'recurrent' 线性注意力、状态空间层把前文累加成的固定大小状态（这才是“不存 KV”）；
  // 'buffer' 压缩器还没攒满的缓冲；'conv' 短卷积的状态。不写就是普通的 K、V 或索引 key
  state?: 'recurrent' | 'buffer' | 'conv';
  how: string;              // 怎么算的，写 config 字段，图下“怎么算的”里显示
}
export interface KvModel {
  id: string;               // 和 models.ts 的 id 一致
  short: string;
  name: string;
  maxLen: number;           // 本页计算采用的原生长度（config 字段）
  maxLenNote: string;
  extLen?: string;          // 文档声明可以扩展到的长度（需要另外配置）
  parts: KvPart[];
  mha: number;              // 对照组每个 token 存多少个数（所有层加起来）
  mhaHow: string;           // 对照组怎么算的：层数、头数、K 和 V 各几维
  why: string;              // 这个模型省在哪，状态句里用
  grouped?: boolean;        // 压缩条目攒够几个 token 才写一条，单步增量不固定
  caveat?: string;          // 图注里补充的口径说明
  source?: string;          // 公开推理实现
}

const all = (T: number) => T;
const win = (w: number) => (T: number) => Math.min(T, w);
const every = (r: number) => (T: number) => Math.floor(T / r);
const regionCapacity = (size: number) => (T: number) => Math.ceil(T / size);
const once = () => 1;
const transformers = (model: string) => `https://github.com/huggingface/transformers/blob/518453161921c2e908a64913949dbaaafba64e3e/src/transformers/models/${model}/modeling_${model}.py`;
const sglang = (model: string) => `https://github.com/sgl-project/sglang/blob/888fd08012199b28e89bdee100497439c473fbf9/python/sglang/srt/models/${model}.py`;
const light = (c: string, p: number) => `color-mix(in srgb, ${c} ${p}%, var(--surface))`;

export const kvModels: KvModel[] = [
  {
    id: 'qwen3-0.6b', short: 'Qwen3-0.6B', name: 'Qwen3-0.6B', maxLen: 32768, maxLenNote: 'config 的 max_position_embeddings',
    parts: [{ label: 'GQA 层的 K、V', color: tone.gqa, per: 28 * 2048, n: all, how: '28 层 × 8 组 KV（num_key_value_heads）× 128 维（head_dim）× K、V 两份 = 每个 token 57,344 个数' }],
    mha: 28 * 16 * 128 * 2,
    mhaHow: '28 层 × 16 个头 × K、V 各 128 维',
    why: '28 层都是 GQA：16 个 query 头共用 8 组 K、V，每个 token 每层存 2048 个数，是 MHA 的一半。',
  },
  {
    id: 'deepseek-v3', short: 'DeepSeek-V3', name: 'DeepSeek-V3', maxLen: 163840, maxLenNote: 'config 的 max_position_embeddings',
    parts: [{ label: 'MLA 的压缩向量和 RoPE 的 k', color: tone.mla, per: 61 * 576, n: all, how: '61 层 × (512 维压缩向量 kv_lora_rank + 64 维 RoPE 的 k qk_rope_head_dim) = 每个 token 35,136 个数' }],
    mha: 61 * 128 * 128 * 2,
    mhaHow: '61 层 × 128 个头 × K、V 各 128 维（DeepSeek-V2 论文表 1 的口径，不算 RoPE 那 64 维）',
    why: 'MLA 每层每个 token 只存 576 个数（512 维压缩向量 + 64 维 RoPE 的 k）；生成时把展开矩阵并进 q 和输出投影，128 个头直接拿压缩向量算。MHA 要存 128 × 128 × 2 = 32,768 个。',
    caveat: '对照组按 DeepSeek-V2 论文表 1 的口径，每头 K、V 各 128 维。',
  },
  {
    id: 'deepseek-v3.2', short: 'DeepSeek-V3.2', name: 'DeepSeek-V3.2', maxLen: 163840, maxLenNote: 'config 的 max_position_embeddings',
    parts: [
      { label: 'MLA 的压缩向量和 RoPE 的 k', color: tone.mla, per: 61 * 576, n: all, how: '61 层 × (512 + 64) 维，和 V3 一样' },
      { label: 'DSA 索引器的 key', color: light(tone.mla, 45), per: 61 * 128, n: all, how: '61 层 × 128 维（index_head_dim）' },
    ],
    mha: 61 * 128 * 128 * 2,
    mhaHow: '61 层 × 128 个头 × K、V 各 128 维，和 V3 同一口径',
    why: '和 V3 一样存 MLA 的 576 个数，DSA 的索引器每层每个 token 还要多存一个 128 维的 key，所以比 V3 大约 22%。DSA 省的是计算，不是显存。',
    caveat: '官方代码把索引器的 key 存成 FP8（另加一个 float32 缩放），按那个口径 128K 时是 9.56 GiB。',
  },
  {
    id: 'deepseek-v4-pro', short: 'DeepSeek-V4-Pro', name: 'DeepSeek-V4-Pro', maxLen: 1048576, maxLenNote: 'config 的 max_position_embeddings',
    parts: [
      { label: 'CSA 层：每 4 个 token 存 1 条', color: tone.csa, per: 30 * 640, n: every(4), how: '30 层（compress_ratios = 4）× ⌊长度 / 4⌋ 条 × (512 维条目 head_dim + 128 维索引 key index_head_dim)。每条由相邻 8 个 token 合成，前后重叠一半' },
      { label: 'HCA 层：每 128 个 token 压成 1 条', color: tone.hca, per: 31 * 512, n: every(128), how: '31 层（compress_ratios = 128）× ⌊长度 / 128⌋ 条 × 512 维' },
      { label: '每层最近 128 个 token 的窗口', color: tone.swa, per: 61 * 512, n: win(128), fixed: 'window', how: '61 层 × 最近 128 个 token（sliding_window）× 512 维' },
      { label: '压缩器还没攒满一组的状态', color: 'var(--fig-soft)', per: 30 * (2 * 8 * 1024 + 2 * 8 * 256) + 31 * (2 * 128 * 512), n: once, width: 4, fixed: 'state', state: 'buffer', how: '推理代码 model.py 的 Compressor 为每个压缩层留两块 float32 缓冲（kv_state、score_state）：CSA 层 8 × 1024（索引器另有 8 × 256），HCA 层 128 × 512。攒够一组才写成一条压缩条目，合计 17.8 MiB' },
    ],
    mha: 61 * 128 * 512 * 2,
    mhaHow: '61 层 × 128 个头 × K、V 各 512 维。512 维本来是 128 个头共用的那一条，所以这个对照偏大',
    grouped: true,
    why: '远处的前文先压缩再存：一半的层每 4 个 token 存 1 条（加索引 key），另一半每 128 个存 1 条。K、V 是同一条 512 维的条目，128 个头共用。',
    caveat: '对照组用的 512 维本来是 128 个头共用的那一条，按它算 MHA 偏大。官方部署用 FP8 和 FP4 存，实际更小。',
  },
  {
    id: 'deepseek-v4.1-flash', short: 'DeepSeek-V4.1-Flash', name: 'DeepSeek-V4.1-Flash', maxLen: 1048576, maxLenNote: 'config 的 max_position_embeddings',
    parts: [
      { label: '4 个 Full 层的压缩 KV 和索引 key', color: tone['csa2-full'], per: 640, n: (T) => 3 * Math.floor(T / 2) + T, how: '第 3、9、15 层每 2 个 token 1 条，第 21 层每个 token 1 条（kv_source_layer_ids、compress_ratios）× (512 + 128) 维；另有 34 层借用它们，2 层只有窗口' },
      { label: '每层最近 128 个 token 的窗口', color: tone.swa, per: 40 * 512, n: win(128), fixed: 'window', how: '40 层 × 最近 128 个 token（sliding_window）× 512 维' },
      { label: '压缩器还没攒满一组的状态', color: 'var(--fig-soft)', per: 3 * 2 * 2 * 512, n: once, width: 4, fixed: 'state', state: 'buffer', how: '第 3、9、15 层每 2 个 token 压 1 条，压缩器各留两块 float32 缓冲（2 × 512），合计 24 KiB' },
    ],
    mha: 40 * 64 * 512 * 2,
    mhaHow: '40 层 × 64 个头 × K、V 各 512 维，每层都看全部前文、不跨层共用。和 V4-Pro 一样偏大',
    grouped: true,
    why: '40 层里只有 4 层自己存全局 KV（第 3、9、15 层每 2 个 token 1 条，第 21 层每个 token 1 条），34 层借用它们，2 层只看窗口；每层另留最近 128 个 token 的窗口。',
    caveat: '按 README，主 KV 用 FP4 存；按推理代码，索引 key 也是 FP4。合起来每个 token 全局部分 890 字节，128K 时约 0.11 GiB；这里按 BF16 算。',
  },
  {
    id: 'gpt-oss-120b', short: 'gpt-oss-120b', name: 'gpt-oss-120b', maxLen: 131072, maxLenNote: 'config 的 max_position_embeddings',
    parts: [
      { label: '全局层的 K、V', color: tone.gqa, per: 18 * 1024, n: all, how: '18 层 × 8 组 KV × 64 维（head_dim）× 2' },
      { label: '窗口层最近 128 个 token', color: tone.swa, per: 18 * 1024, n: win(128), fixed: 'window', how: '18 层 × 最近 128 个 token（sliding_window）× 8 组 × 64 维 × 2；sink 是参数，不占缓存' },
    ],
    mha: 36 * 64 * 64 * 2,
    mhaHow: '36 层 × 64 个头 × K、V 各 64 维，窗口层也改成看全部前文',
    why: '一半的层只看最近 128 个 token，存满就不再变大；另一半看全部前文，64 个 query 头共用 8 组 K、V。',
  },
  {
    id: 'gemma-4-31b', short: 'Gemma 4 31B', name: 'Gemma 4 31B', maxLen: 262144, maxLenNote: 'config 的 max_position_embeddings',
    parts: [
      { label: '10 个全局层的 K、V', color: tone.gqa, per: 10 * 4096, n: all, how: '10 层 × 4 组 KV（num_global_key_value_heads）× 512 维（global_head_dim）× K、V 两份。attention_k_eq_v 是共用投影：K 再过 k_norm 和 RoPE，V 过不带缩放的 v_norm，实现里各存一份' },
      { label: '50 个窗口层最近 1024 个 token', color: tone.swa, per: 50 * 8192, n: win(1024), fixed: 'window', how: '50 层 × 最近 1024 个 token（sliding_window）× 16 组 × 256 维 × 2' },
    ],
    mha: (50 * 32 * 256 + 10 * 32 * 512) * 2,
    mhaHow: '50 个窗口层 × 32 个头 × 256 维，10 个全局层 × 32 个头 × 512 维，K、V 各一份，全部改成看全部前文',
    why: '每 6 层只有 1 层看全部前文，只有这 10 层随长度增长：每层 4 组 KV，每组 512 维。窗口层的 800 MiB 存满就不再变大。',
    caveat: '全局层的 K、V 共用一个投影，两者只差一个逐维缩放和 RoPE，原理上存一份就够（README 说这是为了省显存）。Hugging Face 和 vLLM 目前仍存两份，这里按两份算；只存一份时 128K 约 5.8 GiB。',
  },
  {
    id: 'inkling-2-mini', short: 'Inkling 2 Mini', name: 'Inkling 2 Mini', maxLen: 1048576, maxLenNote: 'config 的 model_max_length',
    parts: [
      { label: '全局层的 K、V（共算 8 次）', color: tone.gqa, per: 8 * 2048, n: all, how: '第 6、24 层各 1 次，第 12、18 层在循环里各 3 次 × 8 组 × 128 维 × 2（loop_config）' },
      { label: '窗口层最近 1024 个 token（共算 40 次）', color: tone.swa, per: 40 * 2048, n: win(1024), fixed: 'window', how: '40 次 × 最近 1024 个 token（sliding_window_size）× 8 组 × 128 维 × 2' },
      { label: '短卷积的状态', color: light(tone.swa, 55), per: 1277952, n: once, width: 4, fixed: 'state', state: 'conv', how: '48 次 × 每次 26,624 个数（sconv_kernel_size = 4）；实现里先转成 float32 再存' },
    ],
    mha: 48 * 24 * 128 * 2,
    mhaHow: '48 次（循环算 3 遍）× 24 个头 × K、V 各 128 维',
    why: '中间 12 层跑 3 遍，每一遍各存一份 KV，所以按 48 层算。其中只有 8 次是看全部前文的全局层，其余 40 次只存最近 1024 个 token。',
    caveat: '“每遍各存一份”来自 Hugging Face 的实现和博客，官方 README 没写。',
  },
  {
    id: 'qwen3.8-27b', short: 'Qwen3.8-27B', name: 'Qwen3.8-27B', maxLen: 262144, maxLenNote: '原生长度，config 的 max_position_embeddings', extLen: '模型卡说可以扩展到 1,000,000 个 token，要另外配置',
    parts: [
      { label: '16 个 GQA 层的 K、V', color: tone.gqa, per: 16 * 2048, n: all, how: '16 层 × 4 组 KV × 256 维 × 2' },
      { label: '48 个 Gated DeltaNet 层的状态', color: tone['gated-deltanet'], per: 48 * 786432, n: once, width: 4, fixed: 'state', state: 'recurrent', how: '48 层 × 48 个 value 头（linear_num_value_heads）× 128 × 128，按 float32' },
      { label: '卷积的状态', color: light(tone['gated-deltanet'], 50), per: 48 * 40960, n: once, fixed: 'state', state: 'conv', how: '48 层 × 10,240 个通道 × 4（linear_conv_kernel_dim）' },
    ],
    mha: 64 * 24 * 256 * 2,
    mhaHow: '64 层 × 24 个头 × K、V 各 256 维，线性注意力层也换成 MHA',
    why: '每 4 层里 3 层是线性注意力，只存一个固定大小的状态（每层 48 个 128 × 128 的矩阵），长度再长也不变；随长度增长的只有 16 个 GQA 层。',
    caveat: '线性注意力的状态按 config 的 mamba_ssm_dtype（float32）算。',
  },
  {
    id: 'qwen3.8-flash-next', short: 'Qwen3.8-Flash-Next', name: 'Qwen3.8-Flash-Next', maxLen: 262144, maxLenNote: '原生长度，config 的 max_position_embeddings', extLen: '模型卡说可以扩展到 1,000,000 个 token，要另外配置',
    parts: [
      { label: '12 个 QSA 层的 K、V', color: tone.qsa, per: 12 * 1024, n: all, how: '12 层 × 2 组 KV × 256 维 × 2' },
      { label: 'QSA 索引器的 key', color: light(tone.qsa, 45), per: 12 * 128, n: all, how: '12 层 × 128 维（indexer_head_dim）；块分数每步现算，不存' },
      { label: '36 个 Gated DeltaNet 层的状态', color: tone['gated-deltanet'], per: 36 * 786432, n: once, width: 4, fixed: 'state', state: 'recurrent', how: '36 层 × 48 个 value 头 × 128 × 128，按 float32' },
      { label: '卷积的状态', color: light(tone['gated-deltanet'], 50), per: 36 * 40960 + 92160, n: once, fixed: 'state', state: 'conv', how: '36 层 × 10,240 × 4，加 n-gram 层的 9 × 10,240' },
    ],
    mha: 48 * 24 * 256 * 2,
    mhaHow: '48 层 × 24 个头 × K、V 各 256 维，线性注意力层也换成 MHA',
    why: '36 个线性注意力层只存固定大小的状态；12 个 QSA 层每层只有 2 组 KV，挑选用的块分数每步现算，不存。',
    caveat: '依据 Hugging Face transformers 的实现；线性注意力的状态按 float32 算。',
  },
  {
    id: 'glm-5.3-flash', short: 'GLM-5.3-Flash', name: 'GLM-5.3-Flash', maxLen: 1048576, maxLenNote: 'config 的 max_position_embeddings',
    parts: [
      { label: '11 个 MLA 层的压缩向量', color: tone.mla, per: 11 * 512, n: all, how: '11 层 × 512 维（kv_lora_rank；qk_rope_head_dim = 0）' },
      { label: 'DSA 索引器的 key', color: light(tone.mla, 45), per: 11 * 128, n: all, how: '11 层 × 128 维' },
      { label: '34 个 KDA 层的状态', color: tone.kda, per: 34 * 1048576, n: once, width: 4, fixed: 'state', state: 'recurrent', how: '34 层 × 64 个头（linear_attn_config.num_heads）× 128 × 128，按 float32' },
      { label: '卷积的状态', color: light(tone.kda, 50), per: 34 * 98304, n: once, fixed: 'state', state: 'conv', how: '34 层 × 3 × 64 × 128 × 4' },
    ],
    mha: 45 * 64 * 256 * 2,
    mhaHow: '45 层 × 64 个头 × K、V 各 256 维，KDA 层也换成 MHA',
    why: '34 个 KDA 层只存固定大小的状态；11 个 MLA 层不带 RoPE，每个 token 存 512 维压缩向量，加索引器的 128 维 key。',
    caveat: '索引器缓存的格式随实现不同，这里和 V3.2 同一口径按 128 维算；KDA 的状态按 float32 算。',
  },
  {
    id: 'kimi-k3.1-pro', short: 'Kimi K3.1 Pro', name: 'Kimi K3.1 Pro', maxLen: 1048576, maxLenNote: 'config 的 max_position_embeddings',
    parts: [
      { label: '24 个 MLA 层的压缩向量和 k', color: tone.mla, per: 24 * 576, n: all, how: '24 层 × (512 + 64) 维（权重 kv_a_proj_with_mqa 是 576 维）' },
      { label: 'DSA 索引器的 key', color: light(tone.mla, 45), per: 24 * 128, n: all, how: '24 层 × 128 维（dsa_config.index_head_dim）' },
      { label: '69 个 KDA 层的状态', color: tone.kda, per: 69 * 1572864, n: once, width: 4, fixed: 'state', state: 'recurrent', how: '69 层 × 96 个头 × 128 × 128，按 float32' },
      { label: '卷积的状态', color: light(tone.kda, 50), per: 69 * 147456, n: once, fixed: 'state', state: 'conv', how: '69 层 × 3 × 12,288 × 4' },
    ],
    mha: 93 * 96 * 128 * 2,
    mhaHow: '93 层 × 96 个头 × K、V 各 128 维（和 V3 同一口径，不算 RoPE 那 64 维），KDA 层也换成 MHA',
    why: '93 层里 69 层是 KDA，只存固定大小的状态；随长度增长的只有 24 个 MLA 层，每层每个 token 576 个数加索引器的 128 维 key。',
    caveat: 'DSA 层存什么是据 config 和权重形状推断的；KDA 的状态按 float32 算。',
  },
  // 以下 8 条依据 2026-11-26 下载的 config.json，推导见 docs/research/kv-cache-per-model-2026-11.md 第 8 节
  {
    id: 'mistral-large-4', short: 'Mistral Large 4', name: 'Mistral Large 4', maxLen: 1048576, maxLenNote: 'config 的 max_position_embeddings（YaRN 从 512 拉长 2048 倍）',
    parts: [
      { label: '63 个层自己的 MLA 压缩向量和 k', color: tone.mla, per: 63 * 576, n: all, how: '72 层里 63 层自己存 KV（kv_source_layers 指向自己），每层 512 维（kv_lora_rank）+ 64 维（qk_rope_head_dim）；另 9 层借第 36 层的，不另存' },
      { label: '44 个层的 DSA 索引器 key', color: light(tone.mla, 45), per: 44 * 128, n: all, how: '44 层自己算索引（indexer_types = full）× 128 维（index_head_dim）；28 层用别层的挑选结果，不存 key' },
    ],
    mha: 72 * 64 * 128 * 2,
    mhaHow: '72 层 × 64 个头 × K、V 各 128 维（qk_head_dim、v_head_dim），每层各存一份',
    why: '63 层各存自己的 576 维 MLA 缓存，另外 9 层借第 36 层的；44 层另存 128 维的索引 key，其余 28 层用别层挑好的位置。',
    caveat: 'Transformers 的共享位置层跳过索引器，共用 KV 的层跳过自己的缓存写入。容量按压缩 MLA 载荷算。',
    source: transformers('mistral_large4'),
  },
  {
    id: 'nemotron-3-ultra', short: 'Nemotron 3 Ultra', name: 'Nemotron 3 Ultra', maxLen: 262144, maxLenNote: 'config 的 max_position_embeddings',
    parts: [
      { label: '12 个注意力层的 K、V', color: tone.gqa, per: 12 * 512, n: all, how: '12 层（layers_block_type = attention）× 2 组 KV（num_key_value_heads）× 128 维（head_dim）× K、V 两份' },
      { label: '48 个 Mamba-2 层的状态', color: tone.mamba, per: 48 * 2097152, n: once, width: 4, fixed: 'state', state: 'recurrent', how: '48 层 × 256 个头（mamba_num_heads）× 64 维（mamba_head_dim）× 128（ssm_state_size），按 mamba_ssm_cache_dtype 的 float32' },
      { label: '卷积的状态', color: light(tone.mamba, 50), per: 48 * 73728, n: once, fixed: 'state', state: 'conv', how: '48 层 × 18,432 个通道（256 × 64 + 2 × n_groups 8 × 128）× 4（conv_kernel）' },
    ],
    mha: 60 * 64 * 128 * 2,
    mhaHow: '60 个注意力和 Mamba 块 × 64 个头 × K、V 各 128 维，Mamba 层也换成 MHA；48 个只有 MoE 的块不算',
    why: '48 个 Mamba-2 层只存固定大小的状态，长度再长也不变；随长度增长的只有 12 个注意力层，每层只有 2 组 KV。',
    caveat: '卷积状态的通道数按 Mamba-2 的常见实现推算（x 加 B、C），config 没直接给；卷积状态按 BF16 算。',
  },
  {
    id: 'minimax-m3.1-flash', short: 'MiniMax-M3.1-Flash', name: 'MiniMax-M3.1-Flash', maxLen: 1048576, maxLenNote: 'config 的 max_position_embeddings',
    parts: [
      { label: '60 个层的 K、V', color: tone['block-sparse'], per: 60 * 1024, n: all, how: '60 层 × 4 组 KV（num_key_value_heads）× 128 维（head_dim）× K、V 两份' },
      { label: '索引器的 key', color: light(tone['block-sparse'], 45), per: 60 * 128, n: all, how: '60 层 × 每个 token 1 条 × 128 维（sparse_index_dim）。4 个索引查询头共用同一个 key' },
    ],
    mha: 60 * 64 * 128 * 2,
    mhaHow: '60 层 × 64 个头 × K、V 各 128 维',
    why: '按块稀疏省的是计算：每个 query 只算 16 块，但每层仍存全部前文的 K、V（4 组），索引器还要多存一份 key。',
    caveat: 'SGLang 实现的索引缓存形状是（token 数，1，128）。BF16 下，128K 的主 KV 为 15 GiB，索引再加 1.875 GiB。',
    source: sglang('minimax_m3'),
  },
  {
    id: 'mimo-v2.6-pro', short: 'MiMo-V2.6-Pro', name: 'MiMo-V2.6-Pro', maxLen: 1048576, maxLenNote: 'config 的 max_position_embeddings',
    parts: [
      { label: '10 个全局层的 K、V', color: tone.gqa, per: 10 * 2560, n: all, how: '10 层（hybrid_layer_pattern = 0）× 8 组 KV × (K 192 维 head_dim + V 128 维 v_head_dim)' },
      { label: '60 个窗口层最近 128 个 token', color: tone.swa, per: 60 * 2560, n: win(128), fixed: 'window', how: '60 层 × 最近 128 个 token（sliding_window）× 8 组 × (192 + 128)；sink 是参数，不占缓存' },
    ],
    mha: 70 * 128 * 320,
    mhaHow: '70 层 × 128 个头 × (K 192 维 + V 128 维)，窗口层也改成看全部前文',
    why: '70 层里只有 10 个全局层随长度增长；60 个窗口层只留最近 128 个 token，存满一共 37.5 MiB。',
  },
  {
    id: 'glm-5.3', short: 'GLM-5.3', name: 'GLM-5.3', maxLen: 1048576, maxLenNote: 'config 的 max_position_embeddings',
    parts: [
      { label: '78 个层的 MLA 压缩向量和 k', color: tone.mla, per: 78 * 576, n: all, how: '78 层 × (512 维 kv_lora_rank + 64 维 qk_rope_head_dim)' },
      { label: '21 个层的 DSA 索引器 key', color: light(tone.mla, 45), per: 21 * 128, n: all, how: '21 层自己算索引（indexer_types = full）× 128 维（index_head_dim）' },
    ],
    mha: 78 * 64 * 512,
    mhaHow: '78 层 × 64 个头 × (K 256 维 qk_head_dim + V 256 维 v_head_dim)',
    why: '每层只存 MLA 的 576 个数；57 层借别层挑好的位置，不用另存索引器的 key。',
    caveat: 'Transformers 只为 full 层创建索引器。容量按压缩 MLA 载荷和未打包的 128 维索引 key 算。',
    source: transformers('glm_moe_dsa'),
  },
  {
    id: 'step-5-preview', short: 'Step-5-Preview', name: 'Step-5-Preview', maxLen: 1048576, maxLenNote: 'config 的 max_position_embeddings',
    parts: [
      { label: '23 个全局层的 K、V', color: tone['sparse-gqa'], per: 23 * 1536, n: all, how: '23 层（layer_types = full_attention）× 4 组 KV（num_attention_groups）× 192 维（head_dim）× K、V 两份' },
      { label: '稀疏索引摘要', color: light(tone['sparse-gqa'], 45), per: 23 * 256, n: regionCapacity(8), width: 1, how: '23 层 × ⌈长度 / 8⌉ 个区域 × 256 维（proxy_dim），每个区域预留 1 条 FP8 摘要' },
      { label: '稀疏索引的待压缩状态', color: 'var(--fig-soft)', per: 23 * 2 * 8 * 256, n: once, fixed: 'state', state: 'buffer', width: 2, how: '23 层 × 两块 BF16 缓冲（pending_key 和 pending_z），各存 8 个 token × 256 维' },
      { label: '69 个窗口层最近 512 个 token', color: tone.swa, per: 69 * 1536, n: win(512), fixed: 'window', how: '69 层 × 最近 512 个 token（sliding_window）× 4 组 × 192 维 × 2' },
    ],
    mha: 92 * 64 * 192 * 2,
    mhaHow: '92 层 × 64 个头 × K、V 各 192 维，窗口层也改成看全部前文',
    why: '23 个全局层存完整的 K、V，并用每 8 个 token 的摘要挑选要算的区域。69 个窗口层只留最近 512 个 token。',
    caveat: '按官方参考实现，索引摘要用 FP8，待压缩状态用 BF16。逻辑载荷按 4 组 KV 各存一次，页取整、元数据和张量并行可能产生的组复制另计。',
    source: 'https://huggingface.co/stepfun-ai/Step-5-Preview/blob/364b3b03fed2477aa0953fe855a2c4c8c48ee3cc/inference/kernel.py#L1858',
  },
  {
    id: 'hy4', short: 'Hy4', name: 'Hy4', maxLen: 1048576, maxLenNote: 'config 的 max_position_embeddings',
    parts: [
      { label: '78 个层的 MLA 压缩向量和 k', color: tone.mla, per: 78 * 576, n: all, how: '78 层 × (512 维 kv_lora_rank + 64 维 qk_rope_head_dim)' },
      { label: '21 个层的 DSA 索引器 key', color: light(tone.mla, 45), per: 21 * 128, n: all, how: '21 层自己算索引（indexer_types = full）× 128 维（index_head_dim）' },
    ],
    mha: 78 * 64 * 512,
    mhaHow: '78 层 × 64 个头 × (K 256 维 qk_head_dim + V 256 维 v_head_dim)',
    why: '和 GLM-5.3 一样：每层存 MLA 的 576 个数，只有 21 个自己算索引的层另存索引器的 key。',
    caveat: 'Transformers 将 MLA 的压缩向量和位置分量各整理成单组，复用选择结果的层不创建索引器。容量只统计主模型，DFly2 草稿缓存另计。',
    source: transformers('hy_v4'),
  },
  {
    id: 'ernie-5.5-flash-preview', short: 'ERNIE 5.5 Flash', name: 'ERNIE 5.5 Flash Preview', maxLen: 1048576, maxLenNote: 'config 的 max_position_embeddings（YaRN 从 64K 拉长 16 倍）',
    parts: [
      { label: 'HCA 层：每 128 个 token 压成 1 条', color: tone.hca, per: 37 * 512, n: every(128), how: '37 层（compress_ratios = 128）× ⌊长度 / 128⌋ 条 × 512 维（head_dim）' },
      { label: '6 个 MLA + DSA 层', color: tone.dsa, per: 6 * 704, n: all, how: '6 层（compress_ratios = -2）× (512 维 hybrid_mla_kv_lora_rank + 64 维 hybrid_mla_qk_rope_head_dim + 128 维索引 key index_head_dim)' },
      { label: '37 个 HCA 层的近处窗口', color: tone.swa, per: 37 * 512, n: win(128), fixed: 'window', how: '37 个 HCA 层 × 最近 128 个 token（sliding_window）× 512 维。MLA 层从自己的主缓存读取窗口位置' },
      { label: 'HCA 压缩器状态', color: 'var(--fig-soft)', per: 37 * 2 * 512, n: win(128), width: 4, fixed: 'window', state: 'buffer', how: '37 层 × 最多 128 个 token × (512 维 KV 状态 + 512 维评分状态)，按 vLLM 的 FP32 状态缓存计，填满约 18.5 MiB' },
    ],
    mha: 64 * 2 * (37 * 512 + 6 * 256),
    mhaHow: '64 个头各存一份 K、V，其中 37 层用 512 维，6 层用 256 维。HCA 的 512 维原本是多头共享的条目，对照偏大',
    grouped: true,
    why: '37 个 HCA 层每 128 个 token 压成 1 条，64 个头共用。6 个 MLA + DSA 层逐 token 存压缩 KV，并把窗口位置和稀疏候选合并后读取同一份主缓存。',
    caveat: '按百度的 vLLM-ERNIE 接线估算逻辑载荷，官方部署可用 FP8 KV 和 FP4 索引。页对齐、缩放和临时工作区另计。',
    source: 'https://github.com/baidu/vLLM-ERNIE/blob/ba322a5634f91d3e6f96ae711df72ddaf3c38b6e/src/vllm_ernie/models/ernie5_5/nvidia/attention.py',
  },
];

// 容量的显示格式：模型页和计算器共用一份，同一个数在两处显示得一样
export function fmtBytes(b: number): { v: string; unit: string } {
  const KiB = 2 ** 10, MiB = 2 ** 20, GiB = 2 ** 30, TiB = 2 ** 40;
  if (b >= TiB) return { v: (b / TiB).toFixed(2), unit: 'TiB' };
  if (b >= GiB) return { v: (b / GiB).toFixed(b >= 10 * GiB ? 1 : 2), unit: 'GiB' };
  if (b >= MiB) return { v: (b / MiB).toFixed(b >= 10 * MiB ? 0 : 1), unit: 'MiB' };
  return { v: (b / KiB).toFixed(1), unit: 'KiB' };
}

export function kvPayload(m: KvModel, T: number, bytesPerValue = 2) {
  const parts = m.parts.map((p) => ({ ...p, bytes: p.per * p.n(T) * (p.width ?? (p.state ? 2 : bytesPerValue)) }));
  return { total: parts.reduce((a, p) => a + p.bytes, 0), parts };
}

export function kvBytes(m: KvModel, T: number, asMha = false) {
  if (asMha) return { total: m.mha * T * 2, parts: [] as (KvPart & { bytes: number })[] };
  return kvPayload(m, T);
}

// 构建时检查：固定大小的部分都要写明存的是什么，免得模型页把压缩器缓冲当成“不存 KV”
for (const m of kvModels) for (const p of m.parts) if (p.fixed === 'state' && !p.state) throw new Error(`kv: ${m.id} 的“${p.label}”是固定大小，要写 state`);
