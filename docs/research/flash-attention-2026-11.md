# FlashAttention 页面事实材料

调研日期：2026-11-26。一手资料都下载了原文核对过，页码指 arXiv PDF 的页码。

## 摘要

- FA1（Dao 等，arXiv 2205.14135，2022-05）：标准注意力把 N×N 的 S、P 写回 HBM，耗时花在读写显存上。FA1 分块并用在线 softmax（每行维护 m、ℓ）把整个注意力融合进一个 kernel；反向不存 P，只存 O 和 (m, ℓ)，用到时在片上重算。HBM 访问量 Θ(N²d²/M)，标准做法是 Θ(Nd+N²)。GPT-2 medium 上注意力的 HBM 读写从 40.3 GB 降到 4.4 GB，耗时从 41.7 ms 降到 7.3 ms（图 2）。
- FA2（Dao，arXiv 2307.08691，2023-07）：FA1 在 A100 上只用到峰值的 25–40%。FA2 把除以 ℓ 推迟到最后，反向只存 logsumexp；外层循环改为 Q 块，在序列长度维上并行；warp 之间从 split-K 改成 split-Q。约快 2 倍，达到峰值的 50–73%，最高 230 TFLOPs/s。
- FA3（Shah 等，arXiv 2407.08608，2024-07）：FA2 在 H100 上只有 35% 利用率。FA3 用 TMA/WGMMA 异步、producer/consumer warp 专用化、两组 warpgroup ping-pong 和组内两阶段流水，把 softmax 藏到矩阵乘后面；FP8 用块量化加非相干处理（随机 ±1 对角阵乘 Hadamard）。FP16 最高 740 TFLOPs/s（75%），FP8 接近 1.2 PFLOPs/s，FP8 误差比逐张量量化的基线低 2.6 倍。
- FA4 确实存在，而且有正式论文：Zadouri、Hoehnerbach、Shah、Liu、Thakkar、Dao，arXiv 2603.05451，2026-03-05 提交。代码更早：2025-06-29 起在官方仓库 `flash_attn/cute` 下提交 Blackwell（sm100）前向。FA4 针对 B200 上的"不对称扩展"：张量核算力翻倍，指数单元和共享内存带宽没涨。做法是 CuTe-DSL（Python）实现、FMA 上多项式模拟 2^x、条件 rescaling（阈值 log2 256 = 8）、TMEM 和 2-CTA MMA。BF16 最高 1613 TFLOPs/s（71%），比 cuDNN 9.13 快至多 1.3 倍，比 Triton 快至多 2.7 倍。
- 四代都是精确注意力，数学上等于 softmax(QKᵀ)V；浮点上因为累加顺序和中间精度不同，结果有微小差别。下文第 6 节的手算例子验证了三种递推都还原一次性 softmax。

---

## 1. FlashAttention-1

出处：Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré，"FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"，arXiv 2205.14135（v2，2022-06-23），NeurIPS 2022。

### 1.1 要解决的问题

- 硬件背景（p3 §2.1）：A100 有 40–80 GB HBM，带宽 1.5–2.0 TB/s；每个 SM 有 192 KB 片上 SRAM，共 108 个 SM，SRAM 带宽估计约 19 TB/s。图 1 左标注的数字是：SRAM 19 TB/s（20 MB），HBM 1.5 TB/s（40 GB），CPU DRAM 12.8 GB/s（>1 TB）。
- 标准注意力（p4 Algorithm 0）分三步，每一步都经过 HBM：算 S = QKᵀ 写回 HBM，读 S 算 P = softmax(S) 写回 HBM，读 P 和 V 算 O = PV 写回。S、P 占 O(N²) 显存。softmax、mask、dropout 是逐元素或归约操作，属于受显存带宽限制的操作（p3–4）。
- 图 1 右（p2）是 GPT-2 上注意力的耗时分解：PyTorch 的 Matmul、Mask、Softmax、Dropout、Matmul 叠起来约 17 ms，融合后的 FlashAttention kernel 约 2 ms，正文写注意力计算快 7.6 倍。各段的毫秒数是我从柱状图上估读的，原文只给了 7.6× 这个数。

### 1.2 做法

**分块（tiling）加在线 softmax**（p4–5 §3.1）。对向量 x：

m(x) = maxᵢ xᵢ，f(x) = [e^{x₁−m(x)}, …]，ℓ(x) = Σ f(x)ᵢ，softmax(x) = f(x)/ℓ(x)

两段拼接 x = [x⁽¹⁾ x⁽²⁾] 时：

- m(x) = max(m(x⁽¹⁾), m(x⁽²⁾))
- ℓ(x) = e^{m(x⁽¹⁾)−m(x)} ℓ(x⁽¹⁾) + e^{m(x⁽²⁾)−m(x)} ℓ(x⁽²⁾)

论文原话（p5）："if we keep track of some extra statistics (m(x), ℓ(x)), we can compute softmax one block at a time"。

**FA1 Algorithm 1**（p5）：外层循环遍历 K、V 块（j），内层遍历 Q 块（i）。块大小 B_c = ⌈M/4d⌉，B_r = min(⌈M/4d⌉, d)。每次内层迭代：

- 第 10 行：m̃ᵢⱼ = rowmax(Sᵢⱼ)，P̃ᵢⱼ = exp(Sᵢⱼ − m̃ᵢⱼ)，ℓ̃ᵢⱼ = rowsum(P̃ᵢⱼ)
- 第 11 行：mᵢⁿᵉʷ = max(mᵢ, m̃ᵢⱼ)，ℓᵢⁿᵉʷ = e^{mᵢ−mᵢⁿᵉʷ} ℓᵢ + e^{m̃ᵢⱼ−mᵢⁿᵉʷ} ℓ̃ᵢⱼ
- 第 12 行：**Oᵢ ← diag(ℓᵢⁿᵉʷ)⁻¹ ( diag(ℓᵢ) e^{mᵢ−mᵢⁿᵉʷ} Oᵢ + e^{m̃ᵢⱼ−mᵢⁿᵉʷ} P̃ᵢⱼ Vⱼ )**，写回 HBM

第 12 行的意思是：旧的 Oᵢ 已经是除过旧 ℓ 的加权平均，先乘回 ℓᵢ 变成未归一化的和，再乘 e^{m_old−m_new} 把指数的基准换到新最大值，加上新块的贡献，最后除以新的 ℓ。

**正确性**（p5 Theorem 1）：Algorithm 1 返回 O = softmax(QKᵀ)V，FLOPs 为 O(N²d)，除输入输出外只需 O(N) 额外内存。

**反向重算**（p5、附录 B.2/B.4 p18–21）：前向只存 O 和每行的 (m, ℓ)。反向时从 SRAM 里的 Q、K、V 块重新算出 S、P。论文说这是一种选择性的梯度检查点，FLOPs 变多了，但 HBM 访问变少，反向反而更快。附录 B.4（p20）还提到：dropout 掩码不存，存随机数生成器状态，反向时重新生成；softmax 梯度里的 Dᵢ = Pᵢᵀ dPᵢ 改写成 dOᵢᵀ oᵢ，变成长度 d 的点积。

**和 Rabe & Staats（arXiv 2112.05682）的区别**（附录 B.5 p22）：两者都分块、都在反向重算。Rabe & Staats 的目标是降低峰值显存，速度和标准注意力相近或略慢；FA1 的目标是减少显存读写次数，快 2–4 倍。FA1 每处理一块就更新一次输出，只保留一份 O，Rabe & Staats 要保留每块的临时输出。在线归一化的思路，论文引用的是 Milakov & Gimelshein 2018，"Online normalizer calculation for softmax"（arXiv 1805.02867，文献 [60]）。

### 1.3 IO 复杂度

- **Theorem 2**（p6）：N 为序列长度，d 为头维度，M 为 SRAM 大小，d ≤ M ≤ Nd。标准注意力需要 **Θ(Nd + N²)** 次 HBM 访问，FlashAttention 需要 **Θ(N²d²M⁻¹)** 次。
- 直观解释（p6）：d 通常是 64–128，M 约 100 KB，d² 比 M 小很多倍。每块 K、V 大小为 Θ(M)，所以要对 Q 扫 Θ(Nd/M) 遍，每遍读 Θ(Nd)，合计 Θ(N²d²/M)。
- **Proposition 3**（p6，下界）：不存在对所有 M ∈ [d, Nd] 都只需 o(N²d²M⁻¹) 次 HBM 访问的精确注意力算法。
- 反向的 HBM 访问量同样是 Θ(N²d²M⁻¹)，标准做法是 Θ(Nd + N²)（p6，附录 B）。

### 1.4 实测数字

| 内容 | 数字 | 出处 |
|---|---|---|
| GPT-2 medium 注意力前向加反向（N=1024，d=64，16 头，batch 64，A100） | 标准：66.6 GFLOPs，HBM 读写 40.3 GB，41.7 ms；FA：75.2 GFLOPs，4.4 GB，7.3 ms | 图 2 左，p6 |
| 块大小的影响 | 块越大 HBM 访问越少、前向越快；超过 256 之后受算术等其他因素限制 | 图 2 中，p6 |
| 注意力单算 | GPT-2 上快 7.6 倍 | 图 1 右，p2 |
| GPT-2 端到端训练（8×A100，OpenWebText） | small：HF 9.5 天，Megatron 4.7 天，FA 2.7 天（3.5×）；medium：HF 21.0 天，Megatron 11.5 天，FA 6.9 天（3.0×）；困惑度相同 | 表 2，p8 |
| BERT-large 训练到 MLM 准确率 72.0%（8×A100，10 次平均） | Nvidia MLPerf 1.1：20.0±1.5 分钟；FA：17.4±1.4 分钟，快 15% | 表 1，p7 |
| Long-Range Arena | 快 2.4 倍 | 表 3，p8 |
| 显存 | 随序列长度线性增长，比精确注意力基线省至多 20 倍 | 图 3 右，p10 |
| 基准测试中的注意力本身 | 序列长度 128–2K 时比 PyTorch 快至多 3 倍 | p3、p10 |

图 2 左很适合做成页面上的核心对比：FLOPs 变多了（66.6 → 75.2），HBM 读写只剩约九分之一（40.3 → 4.4 GB），时间降到约 1/5.7（41.7 → 7.3 ms）。这组数字说明耗时由显存读写决定，和计算量关系不大。

## 2. FlashAttention-2

出处：Tri Dao，"FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning"，arXiv 2307.08691（v1，2023-07-17）。

### 2.1 出发点

- FA1 前向只用到 A100 理论峰值的 30–50%，反向 25–35%；优化过的 GEMM 能到 80–90%（p2）。摘要的说法是 25–40%（p1）。
- 原因（p1–2）：thread block 之间、warp 之间的工作划分不好，造成占用率低或者不必要的共享内存读写。
- 非矩阵乘法 FLOPs 很贵（p5 §3.1）：A100 的 FP16/BF16 矩阵乘峰值 312 TFLOPs/s，非矩阵乘的 FP32 只有 19.5 TFLOPs/s，一个非矩阵乘 FLOP 相当于 16 个矩阵乘 FLOP。

### 2.2 改动

1. **减少非矩阵乘 FLOPs**（p5 §3.1.1）：
   - 输出不再每块都除以 ℓ，只维护未归一化的 Õ，循环结束时乘一次 diag(ℓ⁽ˡᵃˢᵗ⁾)⁻¹。每块只做 Õ ← diag(e^{m_old−m_new}) Õ + P̃V。
   - 反向不再同时存 m 和 ℓ，只存 logsumexp L = m + log ℓ。反向直接用 P = exp(S − L)（Algorithm 2 第 11 行）。
   - 印刷错误提示：FA2 论文 p6 两块示例和 Algorithm 1 第 10 行写的是 diag(e^{m_old−m_new})**⁻¹**·O。按上下文、FA3 Algorithm 1 第 21 行（同样写了 ⁻¹）和我在第 6 节的计算，正确的系数是乘 e^{m_old−m_new}（这个数 ≤ 1），不取倒数。FA4 论文 p9 写的是不带 ⁻¹ 的正确形式。页面上请写成乘 e^{m_old−m_new}。
2. **在序列长度维上并行**（p7–8 §3.2）：FA1 只在 batch 和头数上并行，一个头对应一个 thread block。A100 有 108 个 SM，block 数大于等于 80 左右时才能占满。长序列时 batch 往往很小，SM 会闲着。FA2 把外层循环换成 Q 的行块（i），内层遍历 K、V 块（j）。不同 Q 块互不依赖，各自分给不同的 thread block（图 2 p8）。反向按 K、V 的列块并行，dQ 用原子加累加。论文注明：交换循环顺序和按序列长度并行，最早由 Phil Tillet 在 Triton 实现中提出（p8 脚注 3）。
3. **warp 之间的划分**（p9 §3.3，图 3）：FA1 把 K、V 切给 4 个 warp，Q 所有 warp 共享（"split-K"）；每个 warp 算出 QKᵀ 的一片后，要把中间结果写到共享内存、同步、再相加。FA2 改成把 Q 切给 4 个 warp，K、V 共享；每个 warp 算出的就是自己那几行输出的最终结果，"There is no need for communication between warps"。
4. 因果掩码（p6）：整块都在对角线上方的块直接跳过，相比不带掩码快约 1.7–1.8 倍；每行只有一块需要真正逐元素加掩码。
5. 块大小通常取 {64, 128} × {64, 128}（p9）。

### 2.3 实测数字（A100 80GB SXM4，除非另注）

| 内容 | 数字 | 出处 |
|---|---|---|
| 相对 FA1 | 约 2 倍；基准测试中 1.7–3.0 倍 | p1, p9–10 |
| 峰值利用率 | 前向最高 73%，反向最高 63%；摘要写 50–73% | p1, p2 |
| 最高注意力吞吐 | 230 TFLOPs/s（73%） | p10 |
| 相对 Triton 版 FA | 1.3–2.5 倍 | p9 |
| 相对 PyTorch 标准实现 | 3–10 倍 | p9–10 |
| 端到端 GPT 训练（8×A100） | 最高 225 TFLOPs/s/GPU（72% MFU）。GPT3-2.7B 8k 上下文：无 FA 80，FA1 175，FA2 225 TFLOPs/s | 表 1，p12 |
| 直接跑在 H100 上（未用 TMA 等新指令） | 最高 335 TFLOPs/s | 图 7，p11、p13 |

基准设置（p10）：序列长度 512 到 16k，总 token 数固定为 16k，hidden 2048，头维度 64 或 128。前向 FLOPs 按 4·N²·d·头数计，因果掩码时除以 2，反向按前向的 2.5 倍计。

## 3. FlashAttention-3

出处：Jay Shah*, Ganesh Bikshandi*, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao，"FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision"，arXiv 2407.08608（v2，2024-07-12）。作者单位：Colfax Research、Meta、NVIDIA、Georgia Tech、Princeton、Together AI。作者博客：https://tridao.me/blog/2024/flash3/ （官方 README 给出了链接，正文我没有逐字核对）。

### 3.1 出发点

- FA2 在 H100 上只有 35% 利用率，GEMM 能到 80–90%（p1）。部分原因是 FA2 用的是 Ampere 的指令。更根本的原因是 FA2 的算法按同步模型设计，没有利用异步执行和低精度（p2）。
- H100 SXM5 硬件（p3 表 1）：HBM 80 GiB，3.35 TB/s；L2 50 MiB，12 TB/s；每 SM 228 KiB SMEM，全卡 31 TB/s；每 SM 256 KiB 寄存器。
- 两个异步单元（p3）：TMA（Tensor Memory Accelerator）负责 GMEM 和 SMEM 之间的异步拷贝；WGMMA 是以 warpgroup（4 个 warp）为单位发出的异步张量核矩阵乘，可以直接从共享内存取操作数。
- 指数函数是瓶颈（p5）：H100 SXM5 的 FP16 矩阵乘为 989 TFLOPS，指数等特殊函数只有 3.9 TFLOPS（每 SM 每周期 16 次 × 132 SM × 1830 MHz）。头维度 128 的 FP16 前向中，矩阵乘 FLOPs 是指数运算次数的 512 倍，而指数吞吐低 256 倍，所以指数运算的耗时能达到矩阵乘的 50%。FP8 下矩阵乘吞吐翻倍，指数吞吐不变，问题更严重。

### 3.2 做法

1. **warp 专用化，producer/consumer**（p4–5 §3.1，Algorithm 1）：每个 CTA 分出 producer warpgroup，只负责发 TMA 把 Qᵢ、Kⱼ、Vⱼ 读进 s 级环形 SMEM 缓冲；其余是 consumer warpgroup，只做 WGMMA 和 softmax。producer 用 `setmaxnreg` 让出寄存器，consumer 多拿寄存器。
2. **ping-pong 调度**（p5–6，图 1）：两个 consumer warpgroup 用 `bar.sync` 强制交替。warpgroup 1 做 GEMM（上一轮的 PV 和下一轮的 QKᵀ）时，warpgroup 2 做 softmax，然后对调。指数运算在单独的硬件单元（MUFU）上执行，可以和张量核同时工作。例子：FP16 前向、头维度 128、序列长度 8192 时，从 570 提高到 620–640 TFLOPS（p6）。
3. **warpgroup 内两阶段流水**（p6–7 §3.2，Algorithm 2）：在一个 warpgroup 内部，第 j 轮的 PV 矩阵乘和第 j+1 轮的 softmax 重叠。代价是要多存一份 S_next，每个 thread block 多占 B_r×B_c×4 字节的寄存器。附录 B.3 还给了三阶段版本。
4. **FP8**（p7–9 §3.3）：
   - 布局问题：FP8 WGMMA 要求操作数沿 k 维连续，所以 V 的块要在 kernel 内用 LDSM/STSM 转置；第一次 GEMM 的 FP32 累加器布局和 FP8 操作数布局不同，要用字节置换指令重排。
   - **块量化**：Q、K、V 每个 B_r×d 或 B_c×d 的块各有一个缩放因子，不再整张量共用一个。
   - **非相干处理**：量化前把 Q 和 K 都乘上同一个随机正交矩阵 M。由于 MMᵀ = I，(QM)(KM)ᵀ = QKᵀ，注意力结果不变；QM 的每个元素是 Q 若干元素的随机加权和，离群值被摊开，量化误差变小。M 取随机 ±1 对角阵乘 Hadamard 矩阵，乘法复杂度 O(d log d)，可以和 RoPE 融合（p9）。做法沿用 Chee 等的 QuIP（文献 [9]）和 Tseng 等的 QuIP#（文献 [58]，arXiv 2402.04396）。

### 3.3 实测数字（H100 80GB SXM5）

| 内容 | 数字 | 出处 |
|---|---|---|
| FP16 相对 FA2 | 前向 1.5–2.0 倍，反向 1.5–1.75 倍 | p2, p9 |
| FP16 最高 | 740 TFLOPs/s，75% 利用率（摘要和正文的数字） | p1, p9 |
| FP16 前向分图 | 头维度 128 非因果 16k：648；头维度 256 非因果 16k：756 | 图 5(c)(e)，p10 |
| FP8 前向 | "close to 1.2 PFLOPs/s"；头维度 256 非因果 16k 为 1171 TFLOPs/s | p1，图 7(a) p11 |
| 相对标准注意力 | 3–16 倍 | p9 |
| 消融（batch 4，N=8448，16 头，d=128，非因果） | 完整版 661 TFLOPs/s（3.538 ms）；去掉 GEMM-softmax 流水 582（4.021 ms）；去掉 warp 专用化 570（4.105 ms） | 表 2，p11 |
| 数值误差 RMSE（相对 FP64 参考） | FP16：标准 3.2e-4，FA2 1.9e-4，FA3 1.9e-4。FP8：逐张量基线 2.4e-2，FA3 9.1e-3，去掉块量化 9.3e-3，去掉非相干处理 2.4e-2 | 表 3，p12 |

关于 740：图 5(e) 头维度 256 的柱子最高标到 756（16k），比摘要的 740 高。两个数都来自同一篇论文，页面上引用 740/75% 这个摘要数字比较稳妥。

误差的结论：FP8 时 2.4e-2 / 9.1e-3 ≈ 2.6 倍。测试数据是 N(0,1) + N(0,100)·Bernoulli(0.001)，用来模拟离群值（p11）。去掉非相干处理后误差回到基线水平，去掉块量化影响很小。所以在这个测试里，误差下降几乎全部来自 Hadamard 旋转。FP16 下 FA2 和 FA3 都比标准实现低 1.7 倍，原因是 softmax 的中间结果保持在 FP32（p11）。

## 4. FlashAttention-4

### 4.1 是否存在，有没有论文

存在，有 arXiv 论文：

- Ted Zadouri*, Markus Hoehnerbach*, Jay Shah*, Timmy Liu, Vijay Thakkar, Tri Dao，"FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling"，arXiv **2603.05451v1**，**2026-03-05** 提交（cs.CL）。作者单位：Princeton、Meta、Colfax Research、NVIDIA、Georgia Tech、Together AI。arXiv API 的 published 和 updated 都是 2026-03-05T18:24:49Z，截至调研日只有 v1。
- 代码早于论文。官方仓库 Dao-AILab/flash-attention 的 `flash_attn/cute` 目录提交历史（用 GitHub API 查询）：
  - 2025-06-01：首次提交，用 CuTe-DSL 实现 Sm80 的前向和反向
  - 2025-06-04 到 06-07：Sm90（Hopper）的 WGMMA、TMA、warp 专用化
  - **2025-06-29：`a5e1a3c5` "Add first version of flash_fwd_sm100"**，这是 Blackwell 前向的第一版
  - 2025-09-27：`cc0a79b8` "Write ex2 emulation in a more readable form"
  - 2025-10-19：sm100 反向 kernel（PR #1945）
- PyPI 包 `flash-attn-4`：最早是 0.0.1，2026-02-09 上传；4.0.0b3/b4 于 2026-03-05 上传，和论文同一天；截至 2026-11-25 是 4.0.0b41，仍是 beta。
- 官方 README 现在写的是："FlashAttention-4 is written in CuTeDSL and optimized for Hopper and Blackwell GPUs (e.g. H100, B200)"，用 `pip install flash-attn-4` 安装，接口是 `from flash_attn.cute import flash_attn_func`。也就是说当前代码同时支持 Hopper，论文的实验只在 B200 上做。
- Hot Chips 2025：大会日程里，Tri Dao 在 2025-08-24（周日）的 Tutorial 2 "Kernel Programming (cont)" 中讲了 "Domain specific languages for GPU kernels and automatic kernel authoring with LLMs"（16:00–17:30 时段）。日程标题里没有 FlashAttention-4。坊间说法是"FA4 在 Hot Chips 2025 首次公开"，这次讲座的内容我**未核实**。
- 不要混淆：arXiv 2609.04105（Robert Hu，2026-09，"Hardware-Aware FP4 FlashAttention-4"）是第三方在 FA4 基础上做 FP4 的工作，不是官方 FA4。

总结：2025 年中到 2026 年 3 月之间，FA4 只有开源代码和讲座，期间流传的说法都没有正式发表。2026-03-05 起有了 arXiv 论文，下面的数字都出自这篇论文。论文目前是预印本，我没有查到正式会议版本（**未核实**）。

### 4.2 要解决的问题：不对称扩展

（p2、p4 §2.2）B200 的 FP16/BF16 张量核为 2.25 PFLOPS，H100 约 1 PFLOPS，翻了一倍多。每 SM 每周期 8192 次运算，Hopper 是 4096。另外两种资源没有涨：

- 指数单元 MUFU：每 SM 每周期 16 次，和 Hopper 相同。B300/GB300 涨到 32 次。
- 共享内存读带宽：每 SM 每周期 128 字节，和 Hopper 相同（微基准测量）。

前向的屋顶线分析（p5–6，表 1），单位是周期，tile 为 M×N，头维度 d：

- T_MMA = 4MNd/8192，T_smem = 3MNd/8192，T_exp = MN/16
- M=N=d=128 时：MMA 1024，共享内存 768，指数 1024
- M=256、N=d=128 时：MMA 2048，共享内存 1536，指数 2048

指数单元的耗时已经和矩阵乘相当。论文引言（p2）的说法是：共享内存流量和指数运算的耗时比 MMA 计算多 25–60%。

反向（p10–11，表 3，M=N=d=128）：MMA 2560，共享内存合计 3328，指数 1024。共享内存是瓶颈，比 MMA 多约 30%；用 2-CTA 模式（M=256）后共享内存降到 2688，只比 MMA 多约 5%。

Blackwell 的新硬件（p2–4）：每 SM 有 256 KB 张量内存（TMEM），张量核的累加结果直接写进 TMEM，不占寄存器；MMA tile 是 128×N（Hopper 是 64×N）；MMA 完全异步；2-CTA MMA 模式下，同一 cluster 里的两个 CTA 合作做一次 M=256 的 MMA，每个 CTA 只在自己的共享内存里放一半 B 操作数。Hopper 的 WGMMA 指令不能直接在 Blackwell 上用（p2："lack of forward compatibility for Hopper MMA instructions"）。论文正文用的名字是 TMEM、UMMA、2-CTA；tcgen05 是这代张量核的 PTX 指令族，论文没有用这个词，代码里大量出现（`flash_fwd_sm100.py` 中 25 处）。

### 4.3 做法

1. **新流水线**（p6–7 §3.1.2）：保留 FA3 的 ping-pong，一个 thread block 算两个 128 行的 Q tile（"high"/"low"），一个算矩阵乘时另一个做 softmax。每个 softmax warpgroup 有 128 个线程，**一个线程负责一整行**，求行最大值不再需要 warp 内 shuffle。P 经 TMEM 传给矩阵乘，所以输出的 rescale 可以交给单独的"correction" warpgroup 做，移出关键路径。
2. **用多项式模拟指数**（p7–8 §3.1.3）：2^x = 2^⌊x⌋ · 2^{x−⌊x⌋}。整数部分直接用整数指令写进 IEEE 754 的指数位；小数部分 ∈ [0,1)，用 Sollya 拟合的多项式在 FMA 单元上按 Horner 法计算（Cody–Waite 区间约简）。只对每行 10–25% 的元素用模拟，其余仍走硬件 MUFU.EX2；比例按 tile 配置调。精度见表 2（p8）：3 次多项式在 FP32 层面最大相对误差 8.77e-5，约为硬件的 600 倍；舍入到 BF16 之后与硬件几乎相同（最大相对误差 3.90e-3 对 3.89e-3），在 99% 的输入上与硬件相差不超过 1 个 BF16 ULP。
3. **条件 rescaling**（p9 §3.1.4，式 6）：只有在新最大值比当前所用的 m 大出阈值 τ 时，才更新 m 并把旧的 O、ℓ 乘上 e^{m_old−m_new}；否则继续用旧的 m，新块的 P̃ = e^{S−m_old} 可以大于 1。最后除以 ℓ_final 时，"多出来的"倍数在分子分母里同时出现，相互抵消，结果仍然精确。论文写 τ "typically set to log2(256) = 8.0, corresponding to a rescaling factor of 256.0"。代码里（`flash_fwd_sm100.py` 第 2769 行）16 位 V 时 `rescale_threshold = 8.0`，比较在 log2 尺度上进行（`softmax.py` 的 `acc_scale_ = (row_max_old - row_max_safe) * scale_log2`），对应 e 为底时 τ = 8 ln2 ≈ 5.545；FP8 时阈值为 0，即不跳过。为了避免 warp 分歧，warp 里只要有一个线程需要 rescale，所有线程都做（p9）。代码注释（第 89–94 行）说明了限制：P 最大可达 2^(max_offset+threshold)，必须低于数据类型能表示的最大值，否则会饱和。
4. **反向**（p9–12 §3.2）：用 TMEM 存更多中间结果；用 2-CTA MMA 把操作数 B 的共享内存流量减半；dQ 那一步用 DSMEM 在两个 CTA 之间交换一半 dS，全局原子加的次数减半。另外提供确定性反向模式：按预定顺序用信号量锁串行化归约，速度最高能到非确定性 1-CTA 反向的 75%（p16）。
5. **调度**（p13 §3.3）：采用最长处理时间优先（LPT）。在 H200 上（BF16，头维度 128）MHA 提升 4–8%，MQA 8 提升 7–14%。
6. **语言**（p13–14 §4）：全部用 CuTe-DSL（嵌在 Python 里）写，不含 CUDA C++。单个 kernel 编译时间：FA3 前向 55 s、反向 45 s，FA4 前向 2.5 s、反向 1.4 s，快 22 倍和 32 倍（表 4）。

### 4.4 实测数字（B200，BF16）

| 内容 | 数字 | 出处 |
|---|---|---|
| 最高 | 1613 TFLOPs/s，约 71% 理论峰值 | 摘要 p1，p14 |
| 相对 cuDNN 9.13 | 前向 1.1–1.3 倍 | 图 4 说明，p15 |
| 相对 Triton | 2.1–2.7 倍 | 图 4 说明，p15 |
| 前向，头维度 128，非因果，32K | FA2 432，Triton 703，Gluon 1250，cuDNN 9.13.0 1517，cuDNN 9.19.1.2 1613，FA4 1613 | 图 4 左 p15（柱上标注） |
| 前向，头维度 128，因果，32K | FA2 408，cuDNN 9.13.0 1266，cuDNN 9.19.1 1540，FA4 1576 | 图 4 右 p15 |
| 前向，头维度 (192,128)，因果，32K（DeepSeek V3 配置） | cuDNN 9.13.0 1382，cuDNN 9.19.1.2 1563，FA4 1654 | 图 5 p15 |
| 反向，头维度 128，非因果，16K | FA2 381，cuDNN 9.13.0 1212，cuDNN 9.19.1.2 1280，FA4 1457 | 图 6 左 p16 |

注意事项：
- 图 5 里 FA4 有 1654 的柱子，比摘要的 1613 还高，原因可能是 (192,128) 配置的 FLOPs 算法不同。页面上引用 1613/71% 比较稳妥。
- 图 4 说明里有一句（p15）："Since the initial release of our implementation, newer versions of cuDNN have incorporated many of the techniques described in this paper, yielding similar performance to FA4." 图里 cuDNN 9.19 和 FA4 基本持平。页面上如果写"比 cuDNN 快 1.3 倍"，应注明对比的是 cuDNN 9.13。
- 论文注明 FA3 不能在 B200 上运行（p14 脚注）。

## 5. 一句话说穿

### 5.1 四个版本各自解决的瓶颈

- **v1，显存读写**：GPU 算得快、读写显存慢，标准注意力把 N×N 的 S、P 来回写进 HBM。FA1 分块并用在线 softmax 把整个注意力放进片上一次算完，N×N 矩阵从不落到显存，反向再重算。
- **v2，GPU 没被占满，非矩阵乘开销大**：张量核的矩阵乘比普通浮点运算快 16 倍（A100），FA1 却在 softmax 的除法和 warp 之间的同步上花了太多时间，长序列小 batch 时 SM 还闲着。FA2 推迟归一化，在序列维上并行，按 Q 切分 warp。
- **v3，Hopper 的异步硬件**：H100 的搬数据（TMA）和矩阵乘（WGMMA）都可以异步执行，FA2 却按同步模型等待。FA3 让专门的 warp 搬数据，两组 warpgroup 轮流做矩阵乘和 softmax，把慢的指数运算藏在矩阵乘后面；另外支持 FP8，用 Hadamard 旋转压低误差。
- **v4，Blackwell 的不对称扩展**：B200 的张量核又快了一倍，指数单元和共享内存带宽没变，瓶颈转到 softmax 的指数和共享内存流量。FA4 用 FMA 单元分担一部分指数，最大值涨得不多时跳过 rescale，用 TMEM 和 2-CTA MMA 减少共享内存流量。

### 5.2 整体一句话（供本质句候选，需专家核对）

"FlashAttention 不改注意力的数学，只改计算顺序：把 softmax 拆成可以逐块合并的形式（每行记住目前的最大值 m 和指数和 ℓ，遇到更大的值就把已有结果整体缩放），使整个注意力能在片上一块块算完，N×N 的注意力矩阵从不写回显存。"

### 5.3 "数学上相同，浮点上有微小差别"的依据

- 数学上相同：FA1 Theorem 1（p5）"Algorithm 1 returns O = softmax(QKᵀ)V"，证明见附录 C；FA2 p7 "returns the correct output O = softmax(QKᵀ)V (with no approximation)"；FA1 标题就叫 "Exact Attention"。FA4 的条件 rescaling 也保持精确（p9："This maintains the correctness because at the end of the computation, all accumulated values are renormalized by the true maximum m_final and the final normalizer ℓ_final"）。
- 浮点上有差别：
  - FA3 表 3（p12）：相对 FP64 参考，FP16 下标准实现 RMSE 3.2e-4，FA2/FA3 为 1.9e-4。差别存在，而且 FA 更小，原因是 softmax 中间结果保持在 FP32。
  - Golden 等，"Is Flash Attention Stable?"，arXiv 2405.02803（FA3 引用为 [21]）：摘要写到在 BF16、单次前向的设置下，Flash Attention 的数值偏差比基线注意力大约一个数量级；但对训练权重的影响比低精度训练本身小 2–5 倍。这和 FA3 表 3 的测试条件不同（BF16 对 FP16、对比基准不同），页面上不要只引一边。
  - FA1 表 2（p8）：GPT-2 small 三种实现困惑度都是 18.2；medium 是 HF 14.2、Megatron 14.3、FA 14.3。正文说"achieves the same perplexity … as we do not change the model definition"，附录 E 说训练和验证曲线一致。
  - 反向的 dQ 用原子加，累加顺序不固定，因此默认不确定。官方 README："deterministic: … Whether to use the deterministic implementation of the backward pass, which is slightly slower and uses more memory. The forward pass is always deterministic." FA4 论文 §3.2.4（p12）也单独提供确定性模式。
  - 第 6 节的 float32 实验：分块和一次性计算的结果相差约 7e-8，两者与 FP64 参考的误差在同一量级。
- 建议的页面写法："结果和标准注意力在数学上完全相同；实际浮点结果会因为加法顺序和中间精度不同而有末位级别的差异，和换一种矩阵乘实现带来的差异同一性质。"

## 6. 交互图用的可算例子

设定：一行 8 个分数（已经乘过 1/√d），分两块，每块 4 个。V 的维度取 2，输出 O 是平面上一个点，方便画图。

```
s = [2.0, 1.0, 3.0, 0.5 | 4.0, 1.5, 2.5, 5.0]
V = [[1,0],[0,1],[1,1],[2,1] | [0,2],[1,3],[2,0],[3,2]]
```

脚本：`/tmp/llmu-research/online_softmax_demo.py`，用 `python3 -I` 运行，输出在 `/tmp/llmu-research/online_softmax_demo.out`。脚本算了三种递推：A 是 FA1 每块归一化，B 是 FA2 最后才除以 ℓ，C 是 FA4 条件 rescaling；最后用 float32 在随机数据上比较分块和一次性计算。

### 6.1 一步步的数值（便于做成页面上的表）

**一次性 softmax（参考答案）**：m = 5，ℓ = 1.694709，O = [2.007252, 1.764970]

**FA2 写法（推荐作为页面主线）**：

| 步骤 | m | 缩放因子 e^{m_old−m_new} | 本块 P̃ = e^{s−m} | ℓ | Õ（未归一化） | Õ/ℓ |
|---|---|---|---|---|---|---|
| 初始 | −∞ | | | 0 | [0, 0] | |
| 块 1 | 3 | 0（初始化，无旧值） | [0.367879, 0.135335, 1, 0.082085] | 1.585300 | [1.532049, 1.217420] | [0.966410, 0.767943] |
| 块 2 | 5 | e^{3−5} = 0.135335 | [0.367879, 0.030197, 0.082085, 1] | 1.694709 | [3.401708, 2.991111] | **[2.007252, 1.764970]** |

块 2 的计算展开：ℓ = 0.135335 × 1.585300 + 1.480162 = 1.694709；Õ = 0.135335 × [1.532049, 1.217420] + 块 2 的 P̃V（[3.194367, 2.826351]）。最后的 logsumexp L = m + ln ℓ = 5.527511，与 ln Σe^{sᵢ} 一致，反向只需要存这一个数。

**FA1 写法**：O 每块都保持归一化。块 1 后 O = [0.966410, 0.767943]；块 2 后 O = (1.585300 × 0.135335 × O_old + 1 × [3.194367, 2.826351]) / 1.694709 = [2.007252, 1.764970]。与参考的差为 0.0（float64）。

**FA4 条件 rescaling**（τ = 8 ln2 ≈ 5.545）：块 2 的最大值从 3 涨到 5，涨幅 2 < τ，**跳过** rescale，继续用 m = 3。于是块 2 的 P̃ = e^{s−3} = [2.718282, 0.223130, 0.606531, 7.389056]，最大项 e² ≈ 7.39 > 1。ℓ = 1.585300 + 10.936998 = 12.522298，Õ = [25.135409, 22.101487]，Õ/ℓ = [2.007252, 1.764970]。与参考的差为 2.2e-16，只是浮点舍入。这个例子说明跳过 rescale 只让中间数变大，最后除以 ℓ 时这个倍数在分子分母里抵消。

交互图建议：画出 O 这个二维点从块 1 的位置（0.97, 0.77）跳到最终位置（2.01, 1.76）；同时显示"旧结果被乘 0.135"这一步，说明旧块的权重为什么缩小（新块里出现了更大的分数 5，旧块的指数都要以 5 为基准重算，相当于乘 e^{3−5}）。

### 6.2 浮点顺序

随机数据：N = 4096，d = 64，块大小 128，seed 0，与 float64 一次性结果比较：

```
float64: max|one-shot - ref|=0.000e+00, max|blocked - ref|=1.388e-16, max|blocked - one-shot|=1.388e-16
float32: max|one-shot - ref|=6.642e-08, max|blocked - ref|=1.517e-08, max|blocked - one-shot|=6.799e-08
```

分块和一次性计算在 float32 下相差 ~7e-8，量级和 float32 本身的舍入误差相同。这次运行里分块版离 FP64 参考更近，但这只是一个样例，不能作为"分块更准"的依据。

### 6.3 脚本全文

```python
"""Online softmax worked example for the FlashAttention page.

One query row, 8 scores (already scaled by 1/sqrt(d)), split into 2 blocks of 4.
V has head dim 2 so the output O is a 2-D point that can be plotted.
Shows three variants that must all equal one-shot softmax(s) @ V:
  A. FA1 style: keep O normalized after every block (Alg. 1 line 12 of 2205.14135)
  B. FA2 style: keep un-normalized O~, divide by l once at the end (Alg. 1 of 2307.08691)
  C. FA4 style: conditional rescaling, skip updating m if the jump is <= tau (Eq. 6 of 2603.05451)
Then a float32 check on random data to show order-of-operations rounding differences.
"""
import math

import numpy as np

s = [2.0, 1.0, 3.0, 0.5, 4.0, 1.5, 2.5, 5.0]
V = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0],
     [0.0, 2.0], [1.0, 3.0], [2.0, 0.0], [3.0, 2.0]]
blocks = [range(0, 4), range(4, 8)]
D = 2


def fmt(v):
    return "[" + ", ".join(f"{x:.6f}" for x in v) + "]"


# Reference: one-shot softmax
m_ref = max(s)
e_ref = [math.exp(x - m_ref) for x in s]
l_ref = sum(e_ref)
p_ref = [x / l_ref for x in e_ref]
O_ref = [sum(p_ref[i] * V[i][k] for i in range(8)) for k in range(D)]
print("== Reference: one-shot softmax ==")
print("m =", m_ref, " l =", f"{l_ref:.6f}")
print("P =", fmt(p_ref))
print("O =", fmt(O_ref))

# A. FA1 style: normalized O after each block
print("\n== A. FA1 style (O kept normalized) ==")
m, l, O = -math.inf, 0.0, [0.0] * D
for b, idx in enumerate(blocks, 1):
    sb = [s[i] for i in idx]
    m_t = max(sb)                                   # block max  m~
    p_t = [math.exp(x - m_t) for x in sb]           # P~ = exp(S - m~)
    l_t = sum(p_t)                                  # block sum  l~
    pv_t = [sum(p_t[j] * V[i][k] for j, i in enumerate(idx)) for k in range(D)]
    m_new = max(m, m_t)
    a_old = math.exp(m - m_new) if m != -math.inf else 0.0   # factor on old stats
    a_blk = math.exp(m_t - m_new)                             # factor on this block
    l_new = a_old * l + a_blk * l_t
    O = [(l * a_old * O[k] + a_blk * pv_t[k]) / l_new for k in range(D)]
    print(f"block {b}: scores={sb}")
    print(f"  block max m~={m_t}, P~={fmt(p_t)}, block sum l~={l_t:.6f}")
    print(f"  block P~V={fmt(pv_t)}")
    print(f"  m_new={m_new}, old factor e^(m-m_new)={a_old:.6f}, "
          f"block factor e^(m~-m_new)={a_blk:.6f}")
    print(f"  l_new={l_new:.6f}, O={fmt(O)}")
    m, l = m_new, l_new
print("diff vs reference:", max(abs(O[k] - O_ref[k]) for k in range(D)))

# B. FA2 style: un-normalized accumulator, divide at end
print("\n== B. FA2 style (un-normalized O~, divide once at end) ==")
m, l, Ot = -math.inf, 0.0, [0.0] * D
for b, idx in enumerate(blocks, 1):
    sb = [s[i] for i in idx]
    m_new = max(m, max(sb))
    alpha = math.exp(m - m_new) if m != -math.inf else 0.0
    p_t = [math.exp(x - m_new) for x in sb]          # exp(S - m_new) directly
    l = alpha * l + sum(p_t)
    Ot = [alpha * Ot[k] + sum(p_t[j] * V[i][k] for j, i in enumerate(idx))
          for k in range(D)]
    print(f"block {b}: m={m_new}, rescale alpha=e^(m_old-m_new)={alpha:.6f}, "
          f"P~={fmt(p_t)}")
    print(f"  l={l:.6f}, O~ (un-normalized)={fmt(Ot)}, O~/l={fmt([x / l for x in Ot])}")
    m = m_new
O_B = [x / l for x in Ot]
print("final O = O~/l =", fmt(O_B))
print("logsumexp L = m + log(l) =", f"{m + math.log(l):.6f}",
      " (check: log(sum(exp(s))) =", f"{math.log(sum(math.exp(x) for x in s)):.6f})")
print("diff vs reference:", max(abs(O_B[k] - O_ref[k]) for k in range(D)))

# C. FA4 style: conditional rescaling (paper Eq. 6). The kernel compares in log2 units
#    with threshold 8.0 (factor 2^8 = 256), i.e. tau = 8*ln(2) ~= 5.545 in natural-log units.
print("\n== C. FA4 style (skip rescale unless max grows by more than tau) ==")
tau = 8.0 * math.log(2.0)
print(f"tau = 8*ln2 = {tau:.4f} (natural-log units)")
m, l, Ot = -math.inf, 0.0, [0.0] * D
for b, idx in enumerate(blocks, 1):
    sb = [s[i] for i in idx]
    cand = max(m, max(sb))
    if m == -math.inf or cand - m > tau:
        alpha = math.exp(m - cand) if m != -math.inf else 0.0
        m_use, action = cand, "rescale"
    else:
        alpha, m_use, action = 1.0, m, "skip (keep stale m)"
    p_t = [math.exp(x - m_use) for x in sb]
    l = alpha * l + sum(p_t)
    Ot = [alpha * Ot[k] + sum(p_t[j] * V[i][k] for j, i in enumerate(idx))
          for k in range(D)]
    print(f"block {b}: true running max={cand}, used m={m_use}, action={action}")
    print(f"  P~={fmt(p_t)} (largest entry e^{max(sb) - m_use:g} = "
          f"{math.exp(max(sb) - m_use):.4f})")
    print(f"  l={l:.6f}, O~={fmt(Ot)}")
    m = m_use
O_C = [x / l for x in Ot]
print("final O = O~/l =", fmt(O_C))
print("diff vs reference:", max(abs(O_C[k] - O_ref[k]) for k in range(D)))

# Floating-point order check on random data (float32 vs float64 reference)
print("\n== Float32: blocked vs one-shot on random data ==")
rng = np.random.default_rng(0)
N, d, Bc = 4096, 64, 128
q = rng.standard_normal(d)
K = rng.standard_normal((N, d))
Vr = rng.standard_normal((N, d))
s64 = (K @ q) / math.sqrt(d)


def oneshot(sv, Vm, dt):
    sv, Vm = sv.astype(dt), Vm.astype(dt)
    e = np.exp(sv - sv.max())
    return (e / e.sum()) @ Vm


def blocked(sv, Vm, dt, bc):
    sv, Vm = sv.astype(dt), Vm.astype(dt)
    m, l, acc = dt(-np.inf), dt(0), np.zeros(Vm.shape[1], dtype=dt)
    for j in range(0, len(sv), bc):
        sb, vb = sv[j:j + bc], Vm[j:j + bc]
        m_new = max(m, sb.max())
        a = np.exp(m - m_new).astype(dt)
        p = np.exp(sb - m_new)
        l = a * l + p.sum()
        acc = a * acc + p @ vb
        m = m_new
    return acc / l


ref = oneshot(s64, Vr, np.float64)
for dt in (np.float64, np.float32):
    o1, o2 = oneshot(s64, Vr, dt), blocked(s64, Vr, dt, Bc)
    print(f"{dt.__name__}: max|one-shot - ref|={np.abs(o1 - ref).max():.3e}, "
          f"max|blocked - ref|={np.abs(o2 - ref).max():.3e}, "
          f"max|blocked - one-shot|={np.abs(o2 - o1).max():.3e}")
```

### 6.4 输出全文

```
== Reference: one-shot softmax ==
m = 5.0  l = 1.694709
P = [0.029378, 0.010808, 0.079858, 0.006555, 0.217075, 0.017819, 0.048436, 0.590072]
O = [2.007252, 1.764970]

== A. FA1 style (O kept normalized) ==
block 1: scores=[2.0, 1.0, 3.0, 0.5]
  block max m~=3.0, P~=[0.367879, 0.135335, 1.000000, 0.082085], block sum l~=1.585300
  block P~V=[1.532049, 1.217420]
  m_new=3.0, old factor e^(m-m_new)=0.000000, block factor e^(m~-m_new)=1.000000
  l_new=1.585300, O=[0.966410, 0.767943]
block 2: scores=[4.0, 1.5, 2.5, 5.0]
  block max m~=5.0, P~=[0.367879, 0.030197, 0.082085, 1.000000], block sum l~=1.480162
  block P~V=[3.194367, 2.826351]
  m_new=5.0, old factor e^(m-m_new)=0.135335, block factor e^(m~-m_new)=1.000000
  l_new=1.694709, O=[2.007252, 1.764970]
diff vs reference: 0.0

== B. FA2 style (un-normalized O~, divide once at end) ==
block 1: m=3.0, rescale alpha=e^(m_old-m_new)=0.000000, P~=[0.367879, 0.135335, 1.000000, 0.082085]
  l=1.585300, O~ (un-normalized)=[1.532049, 1.217420], O~/l=[0.966410, 0.767943]
block 2: m=5.0, rescale alpha=e^(m_old-m_new)=0.135335, P~=[0.367879, 0.030197, 0.082085, 1.000000]
  l=1.694709, O~ (un-normalized)=[3.401708, 2.991111], O~/l=[2.007252, 1.764970]
final O = O~/l = [2.007252, 1.764970]
logsumexp L = m + log(l) = 5.527511  (check: log(sum(exp(s))) = 5.527511)
diff vs reference: 0.0

== C. FA4 style (skip rescale unless max grows by more than tau) ==
tau = 8*ln2 = 5.5452 (natural-log units)
block 1: true running max=3.0, used m=3.0, action=rescale
  P~=[0.367879, 0.135335, 1.000000, 0.082085] (largest entry e^0 = 1.0000)
  l=1.585300, O~=[1.532049, 1.217420]
block 2: true running max=5.0, used m=3.0, action=skip (keep stale m)
  P~=[2.718282, 0.223130, 0.606531, 7.389056] (largest entry e^2 = 7.3891)
  l=12.522298, O~=[25.135409, 22.101487]
final O = O~/l = [2.007252, 1.764970]
diff vs reference: 2.220446049250313e-16

== Float32: blocked vs one-shot on random data ==
float64: max|one-shot - ref|=0.000e+00, max|blocked - ref|=1.388e-16, max|blocked - one-shot|=1.388e-16
float32: max|one-shot - ref|=6.642e-08, max|blocked - ref|=1.517e-08, max|blocked - one-shot|=6.799e-08
```

## 7. 出处清单

- FA1：https://arxiv.org/abs/2205.14135 （v2 PDF，34 页）
- FA2：https://arxiv.org/abs/2307.08691 （v1 PDF，14 页）
- FA3：https://arxiv.org/abs/2407.08608 （v2 PDF，22 页）；博客 https://tridao.me/blog/2024/flash3/ （仅确认 README 链接，正文未核对）
- FA4：https://arxiv.org/abs/2603.05451 （v1 PDF，20 页）
- 官方仓库：https://github.com/Dao-AILab/flash-attention （README；`flash_attn/cute/softmax.py`、`flash_fwd_sm100.py`；`flash_attn/cute` 的提交历史）
- PyPI：https://pypi.org/project/flash-attn-4/
- Hot Chips 2025 日程：https://hc2025.hotchips.org/
- Golden 等，"Is Flash Attention Stable?"：https://arxiv.org/abs/2405.02803 （只读了摘要）
- Milakov & Gimelshein，"Online normalizer calculation for softmax"：arXiv 1805.02867（FA1 引用，原文未读）
- Rabe & Staats，"Self-attention does not need O(n²) memory"：arXiv 2112.05682（FA1 引用，原文未读）

未核实的内容：Hot Chips 2025 讲座是否介绍了 FA4；FA4 是否有会议正式版；FA3 博客正文；FA1 图 1 右各段的毫秒数（估读）。
