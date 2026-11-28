## 摘要
- 建议页面围绕一个问题展开：**少存一些位以后，怎样让这一层的输出尽量不变？**
- RTN 各自取最近的格点；GPTQ 利用输入通道之间的相关性，把已产生的量化误差补偿到尚未量化的权重中。**依据：GPTQ 第 3—4 节。** ([arxiv.org](https://arxiv.org/pdf/2210.17323))
- AWQ 调整各输入通道获得的有效量化精度；SmoothQuant 则平衡权重与激活的量化难度，两者不能混为一谈。**依据：AWQ 第 3 节、SmoothQuant 第 4 节。** ([arxiv.org](https://arxiv.org/html/2306.00978v5))
- QAT 把量化放进训练前向，让参数适应误差；PTQ 不等于“不需要数据”，也不等于“完全不调整权重”。 ([arxiv.org](https://arxiv.org/html/2305.17888))
- 网站引用的 GPTQ 困惑度数字正确；AWQ 文案中“步长基本不变、误差缩小到原来的倒数比例”需要补充条件。 ([arxiv.org](https://arxiv.org/pdf/2210.17323))
- 下文区分论文实测、数学推导和自建示例；两组示例已用 `python3 -I -c` 在内存中计算，完整脚本和输出附后。

**执行范围：**只读了仓库说明及相关文案，没有修改文件，没有运行 npm 或 git。以下公式用于普通回复，使用 `\( ... \)` 和 `\[ ... \]`。

---

## 1. 基础：究竟量化了什么

### 1.1 先统一符号

全文使用：

\[
Y=WX,\qquad
W\in\mathbb R^{d_{\mathrm{out}}\times d_{\mathrm{in}}},
\quad
X\in\mathbb R^{d_{\mathrm{in}}\times n}.
\]

- \(W\) 的**一行**对应一个输出通道。
- \(W\) 的**一列**对应一个输入通道。
- \(X\) 的一列是一条输入样本；校准时可以把不同 token 的输入排成这些列。
- 下文 \(Q(W)\) 表示**量化后再反量化得到的近似实数矩阵**，不是整数编码本身。

区分两个目标很重要：

\[
\underbrace{\|W-Q(W)\|_F}_{\text{权重本身有多接近}}
\qquad\text{与}\qquad
\underbrace{\|WX-Q(W)X\|_F}_{\text{这一层的输出有多接近}}.
\]

**GPTQ 的层重建目标针对后者，而不是单独最小化前者。来源：GPTQ 第 3 节。** ([arxiv.org](https://arxiv.org/pdf/2210.17323))

### 1.2 非对称量化：刻度加零点

设整数编码范围为 \([q_{\min},q_{\max}]\)，量化步长为 \(\Delta>0\)，整数零点为 \(z\)：

\[
q(r)=
\operatorname{clamp}
\left(
\operatorname{round}\left(\frac r\Delta\right)+z,\,
q_{\min},q_{\max}
\right),
\]

\[
\hat r=\Delta\bigl(q(r)-z\bigr).
\]

其中：

- **scale \(\Delta\)**：相邻格点相隔多远。
- **zero-point \(z\)**：实数零对应哪个整数编码，不是“把所有数减去均值”。
- **round**：选择最近的整数；恰好在中点时，需要另行规定舍入规则。
- **clamp**：超出编码范围时，截到最近的端点。

对包含零的目标区间 \([\ell,u]\)，一种常见的 min-max 选择是：

\[
\Delta=\frac{u-\ell}{q_{\max}-q_{\min}},
\]

\[
z=
\operatorname{clamp}
\left(
\operatorname{round}
\left(q_{\min}-\frac{\ell}{\Delta}\right),
q_{\min},q_{\max}
\right).
\]

零点取整以后，实际可表示区间的端点不一定恰好等于原来的 \(\ell,u\)。

**来源：Jacob 等《Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference》，arXiv:1712.05877，第 2.1 节、式 (1)，给出仿射表示 \(r=S(q-Z)\)；上面将其展开为显式的量化、裁剪和反量化步骤。** ([arxiv.org](https://arxiv.org/pdf/1712.05877))

### 1.3 对称量化：以零为中心

一种方便讲解的**对称窄范围**约定是：

\[
K=2^{b-1}-1,\qquad
q_{\min}=-K,\quad q_{\max}=K,\quad z=0,
\]

\[
\Delta=\frac{\max |r|}{K},
\qquad
q(r)=\operatorname{clamp}
\left(\operatorname{round}(r/\Delta),-K,K\right),
\qquad
\hat r=\Delta q(r).
\]

它保留正负对称，因此有一个二进制编码不用。也有实现使用完整的有符号整数范围；**不能只凭“INT4”就确定端点、舍入和裁剪规则。**全零组需要单独处理，避免除零。

**来源：SmoothQuant 第 2 节、式 (1)，以及 LLM-QAT 第 2.2.2 节、式 (3) 使用上述分母约定。** ([arxiv.org](https://arxiv.org/pdf/2211.10438v7))

### 1.4 粒度：哪些数共用一把“尺子”

| 粒度 | 在本文矩阵约定下的意思 | 主要取舍 |
|---|---|---|
| per-tensor | 整个 \(W\) 共用一组 \(\Delta,z\) | 元数据少，但一个极端值可能影响整张矩阵 |
| per-channel | 必须说明是哪种通道；权重量化常见的是每个输出通道，即每行单独一组参数 | 不同行可以使用不同量程 |
| per-group | 例如将每一行沿输入维切成小组，每组单独一组参数 | 量程更局部，但 scale、zero-point 等元数据更多 |

**group size 128** 通常指每组包含 128 个权重元素，不是“128 位”，也不是默认一个 \(128\times128\) 方块。**AWQ 表 3 使用该组大小；GPTQ 默认实验采用每行非对称量化，细粒度分组是另一个配置。** ([arxiv.org](https://arxiv.org/html/2306.00978v5))

还要区分：

> **AWQ 的通道缩放 \(s_j\)，与量化器的步长 \(\Delta_g\)，不是同一个东西。**  
> 前者重参数化输入通道，后者决定某个量化组的格点间距。([arxiv.org](https://arxiv.org/html/2306.00978v5))

### 1.5 W4A16、W8A8

- **W4A16**：权重位宽为 4，激活位宽为 16。在本文讨论的 GPTQ/AWQ 权重量化场景中，通常是低位整数权重，以及 FP16/BF16 激活。
- **W8A8**：权重和激活都采用 8 位表示；SmoothQuant 讨论的是 INT8 权重和 INT8 激活。
- 这两个标签**没有说明**累加精度、KV cache 精度、量化粒度，也不能保证模型的每个算子都使用该精度。存储位宽也不必等于执行乘加时的位宽。**来源：AWQ 第 4 节、SmoothQuant 图 6 及表 2；GPTQ 原论文也明确讨论了低位权重存储与乘法硬件支持的区别。** ([arxiv.org](https://arxiv.org/html/2306.00978v5))

### 1.6 为什么 LLM 激活特别难量化

关键不只是“有几个大数”，而是论文观察到的**系统性离群通道**：较大的激活会反复集中在少数特征维度上。若许多通道共享量程，离群值会拉大步长，让其余较小数值挤在少数格点上；直接裁掉离群值又可能损伤模型功能。**来源：LLM.int8() 第 4 节；SmoothQuant 第 3 节。** ([arxiv.org](https://arxiv.org/html/2208.07339))

**LLM.int8() 的典型做法**是把输入通道拆开：

\[
WX
=
W_{:,\mathcal O}X_{\mathcal O,:}
+
W_{:,\mathcal R}X_{\mathcal R,:},
\]

其中 \(\mathcal O\) 是离群特征维，\(\mathcal R\) 是其余维。离群部分保留高精度矩阵乘法，其余部分做 INT8，再把结果相加。因此它是**混合精度分解**，不是“所有元素都直接变成 INT8”。**来源：Dettmers 等，arXiv:2208.07339v2，第 3.1—3.2 节。** ([arxiv.org](https://arxiv.org/html/2208.07339))

---

## 2. PTQ：挑几种方法讲清楚

### 2.1 RTN：先有一个不做补偿的基线

**解决什么：**把已经训练好的权重映射到低位格点。

**核心做法：**

\[
\hat W=Q_{\Delta,z}(W).
\]

一旦格点确定，每个元素独立取最近值，不看这一点误差经过 \(X\) 以后会怎样，也不调整其他元素补偿。

**需要什么：**

- 纯权重 min-max RTN 可以直接从权重计算量程，不需要校准输入。
- 不需要反向传播。
- 如果同时量化激活，还必须说明激活量程来自离线校准，还是运行时动态统计。

**典型结果：**见后面的结果表，RTN 是 GPTQ、AWQ 对比的基线。**GPTQ 第 5 节明确规定：RTN 与 GPTQ 使用相同的每行非对称格点。** ([arxiv.org](https://arxiv.org/pdf/2210.17323))

### 2.2 GPTQ：现在舍入，后面的权重帮忙补偿

**解决什么：**独立舍入忽略了输入通道的相关性；两个通道经常共同变化时，其中一个权重的误差，可以部分由另一个权重的调整抵消。

其层重建目标为：

\[
\min_{\hat W}\|WX-\hat WX\|_F^2.
\]

对某一行权重，令误差为 \(\delta w\)，则：

\[
L=\delta w\,XX^\mathsf T\delta w^\mathsf T,
\qquad H=2XX^\mathsf T.
\]

**这里的 \(H\) 是层输出平方误差的 Hessian，不是整个语言模型训练损失的 Hessian。来源：GPTQ 第 3 节。** ([arxiv.org](https://arxiv.org/pdf/2210.17323))

设当前尚未量化的列集合为 \(F\)，其 Hessian 逆为 \(G=H_F^{-1}\)。把第 \(i\) 列量化为 \(\hat W_{:,i}\) 后，记：

\[
e_i=W_{:,i}-\hat W_{:,i}.
\]

对其余尚未量化的列做：

\[
W_{:,F\setminus\{i\}}
\leftarrow
W_{:,F\setminus\{i\}}
-
\frac{e_i}{G_{ii}}\,
G_{i,F\setminus\{i\}}.
\]

右侧是列向量与行向量的外积。**不是把误差平均分给后面的权重，而是按输入相关性决定补偿方向和大小。**

工程上还要解释两件事：

- **懒批量更新**：先在当前列块内逐列处理，攒下误差，再通过一次矩阵乘法更新块外剩余列。
- **Cholesky 与阻尼**：实际实现给 Hessian 对角线加阻尼，并使用逆 Hessian 的 Cholesky 因子组织更新，减少反复更新逆矩阵的数值问题。官方代码变量 `Hinv` 在分解后存的是三角因子，不能还把它当完整逆矩阵直接套公式。**来源：GPTQ 第 4 节、算法 1；官方 `gptq.py`。** ([arxiv.org](https://arxiv.org/pdf/2210.17323))

**需要什么：**校准输入，用来统计 \(XX^\mathsf T\)；**不需要反向传播训练权重**。另外，代码中的 `blocksize` 与量化的 `groupsize` 是两个独立参数，含义不同。([raw.githubusercontent.com](https://raw.githubusercontent.com/IST-DASLab/gptq/main/gptq.py))

### 2.3 AWQ：把有限的精度更多地留给输出敏感的通道

**解决什么：**同样大小的权重误差，乘上不同幅度的输入，造成的输出误差不同。

AWQ 用校准输入的平均绝对幅度作为通道重要性的代理：

\[
(s_X)_j=\frac1n\sum_t|X_{j,t}|,
\qquad
s_j=(s_X)_j^\alpha,
\qquad
S=\operatorname{diag}(s).
\]

先做精确的等价变换：

\[
WX=(WS)(S^{-1}X),
\]

再只量化变换后的权重：

\[
\hat Y=Q(WS)S^{-1}X.
\]

通过搜索 \(\alpha\)，选择输出误差较小的方案：

\[
\alpha^*=
\arg\min_\alpha
\left\|WX-Q(WS(\alpha))S(\alpha)^{-1}X\right\|_F^2.
\]

**来源：AWQ 第 3.2 节；官方 `auto_scale.py` 的 `get_act_scale()` 和 `_search_module_scale()`。官方实现还对缩放做数值保护和整体归一化。** ([arxiv.org](https://arxiv.org/html/2306.00978v5))

**需要什么：**校准数据，用来统计激活和比较候选缩放后的输出误差；**不用反向传播**。它不是“完全不比较输出”，而是不通过梯度下降拟合整张权重。([raw.githubusercontent.com](https://raw.githubusercontent.com/mit-han-lab/llm-awq/main/awq/quantize/auto_scale.py))

#### 为什么放大可能减小误差？——必须带上条件

下面是从均匀舍入规则直接得到的解释。设缩放后，该组步长变为 \(\Delta'\)。没有发生裁剪时：

\[
\left|
\frac{Q_{\Delta'}(s_jw)}{s_j}-w
\right|
\leq
\frac{\Delta'}{2s_j}.
\]

原来的误差上界是 \(\Delta/2\)，因此**上界的比值**为：

\[
\frac{\Delta'}{\Delta}\frac1{s_j}.
\]

只有当 \(\Delta'\) 没有同比增大，放大再除回去才有利；若 \(\Delta'\approx\Delta\)，上界才约缩小为原来的 \(1/s_j\)。

这也不是“每个具体权重的实际误差必然下降”：格点跨越、舍入位置变化、其他通道受影响，都可能改变结果。**AWQ 论文表 2 本身就展示了缩放增大以后步长变化，以及继续放大反而使整体困惑度变差的情况。** ([arxiv.org](https://arxiv.org/html/2306.00978v5))

### 2.4 SmoothQuant：别让激活独自承担量化难度

**解决什么：**目标是 W8A8，激活也必须量化；单独照顾权重不够。

定义每个输入通道的幅度：

\[
m_{X,j}=\max_t|X_{j,t}|,
\qquad
m_{W,j}=\max_i|W_{i,j}|.
\]

缩放为：

\[
s_j=
\frac{m_{X,j}^{\alpha}}
     {m_{W,j}^{\,1-\alpha}},
\qquad
WX=(WS)(S^{-1}X).
\]

这里沿用本文的 \(WX\) 记法，与论文的矩阵摆放方向互为转置。它先把过大的激活除小，同时把相应权重乘大，然后对两边都做低精度表示。**来源：SmoothQuant 第 4 节、式 (3)—(4)。** ([arxiv.org](https://arxiv.org/html/2211.10438))

从公式可直接看出，当 \(\alpha=\tfrac12\) 时：

\[
\max_t|(S^{-1}X)_{j,t}|
=
\max_i|(WS)_{i,j}|
=
\sqrt{m_{X,j}m_{W,j}}.
\]

这就是“平衡”的具体含义，而不是把离群信息删除。

**需要什么：**校准输入以估计激活范围；权重范围可直接计算；不用反向传播。缩放可以在满足结构条件时融合进前面的算子。**它与 AWQ 使用相似的等价变换，但优化对象不同：AWQ 重点保护低位权重，SmoothQuant 要让权重和激活同时适合量化。** ([arxiv.org](https://arxiv.org/html/2211.10438))

### 2.5 典型结果：只在同一实验设置内比较

**以下数字均为论文报告的困惑度，不是本次复现实验；越低越好。**

| 方法与实验对象 | 全精度基线 | 直接量化基线 | 方法结果 | 精确出处 |
|---|---:|---:|---:|---|
| GPTQ：OPT-175B，WikiText2，W4A16，每行非对称量化 | 8.34 | RTN：10.54 | GPTQ：8.37 | **arXiv:2210.17323v2，表 3；格点设置见第 5 节** ([arxiv.org](https://arxiv.org/pdf/2210.17323)) |
| AWQ：OPT-6.7B，WikiText，W3A16，group size 128 | 10.86 | RTN：23.54 | AWQ：11.39 | **arXiv:2306.00978v5，表 3；该部分 WikiText 评测说明见表 1** ([arxiv.org](https://arxiv.org/html/2306.00978v5)) |
| SmoothQuant：OPT-IML-30B，WikiText-2，W8A8 | 14.26 | 朴素 W8A8：576.53 | SmoothQuant-O3：14.37 | **arXiv:2211.10438v7，表 5；基线配置见表 2** ([arxiv.org](https://arxiv.org/html/2211.10438)) |

**SmoothQuant 的口径特别说明：**原表将基线命名为 **W8A8**，不是 GPTQ/AWQ 实验中的 weight-only RTN；它采用 per-tensor 权重和动态 per-tensor 激活量化。不能把这一列改写成“与 GPTQ 相同的 RTN”。([arxiv.org](https://arxiv.org/html/2211.10438))

### 2.6 旋转类方法：一句补充足够

**QuaRot** 用包括随机化 Hadamard 变换在内的正交变换，将集中的幅度分散到更多坐标，同时通过配对变换保持全精度计算等价；**SpinQuant** 进一步学习旋转矩阵，因此会使用梯度优化，但原始模型权重固定。它们提醒我们：离群问题也与“选择了什么坐标系”有关，PTQ 不宜简单定义成“绝不使用梯度”。**来源：QuaRot，arXiv:2404.00456，第 3—4 节；SpinQuant，arXiv:2405.16406，第 3 节。** ([arxiv.org](https://arxiv.org/html/2404.00456v2))

---

## 3. QAT：让模型在训练时就承受量化误差

### 3.1 前向伪量化，反向近似传梯度

前向中仍可以保留浮点主权重 \(w\)，但送进计算的是：

\[
\hat w=
\Delta
\left[
\operatorname{clamp}
\left(
\operatorname{round}(w/\Delta)+z,\,
q_{\min},q_{\max}
\right)-z
\right].
\]

这叫**伪量化**：数值落到低位格点上，但训练过程不一定真的使用整数乘法。**来源：Jacob 等，第 3 节的量化训练方案。** ([arxiv.org](https://arxiv.org/pdf/1712.05877))

问题在于，round 的真实导数几乎处处为零。STE 采用替代梯度，例如在未裁剪范围内取：

\[
\frac{\partial\hat w}{\partial w}\approx1,
\qquad
\frac{\partial L}{\partial w}
\approx
\frac{\partial L}{\partial\hat w}.
\]

有些实现会在裁剪范围外将梯度置零。**这是人为选择的梯度估计，不是“round 实际上可导”。STE 的原始讨论见 Bengio 等，arXiv:1308.3432。** ([arxiv.org](https://arxiv.org/abs/1308.3432))

### 3.2 与 PTQ 的取舍

| | 本文的典型 PTQ | QAT |
|---|---|---|
| 主要操作 | 选量程、变换坐标、补偿或分配量化误差 | 在量化前向条件下继续训练可学习参数 |
| 数据 | RTN 可不需要；GPTQ/AWQ/SmoothQuant 需要校准输入 | 需要训练输入，可以是真实数据，也可以是合成数据 |
| 成本 | 通常不承担完整微调的优化器、反向激活等成本 | 需要训练计算及相应显存 |
| 适用判断 | 先检查 PTQ 是否已满足质量和部署要求 | 当低位精度损伤较大，且训练资源允许时考虑 |

**这是方法机制上的取舍，不是“QAT 在所有模型、所有位宽下一定胜出”。依据：GPTQ 第 2 节、LLM-QAT 第 2—3 节。** ([arxiv.org](https://arxiv.org/pdf/2210.17323))

### 3.3 LLM-QAT：不用原始预训练集，不等于不用数据

Liu 等的 **LLM-QAT，arXiv:2305.17888**：

1. 用预训练模型生成文本。
2. 用全精度教师在这些输入上的输出分布提供软目标。
3. 训练带量化操作的学生，同时考虑权重、激活和 KV cache。

蒸馏目标可写成：

\[
L_{\mathrm{KD}}
=
-\sum_t\sum_v
p_T(v\mid x_{<t})
\log p_{\theta,Q}(v\mid x_{<t}).
\]

因此论文的 **data-free** 指不依赖原始训练数据，并非没有训练样本或无需反向传播。**来源：LLM-QAT 第 2.1 节、图 1、式 (4)。** ([arxiv.org](https://arxiv.org/pdf/2305.17888))

一个可引用的结果是：

| LLaMA-7B，原文 Wiki2 列 | 位宽按 W-A-KV 排列 | 困惑度 |
|---|---|---:|
| 全精度 | 16-16-16 | 10.4 |
| RTN | 4-8-4 | 151.4 |
| LLM-QAT | 4-8-4 | 11.6 |

**出处：arXiv:2305.17888v1，表 2，已核对 PDF 表头。这里只比较这张表内部的结果，不与其他论文的 LLaMA 困惑度横比。** ([arxiv.org](https://arxiv.org/pdf/2305.17888))

### 3.4 可选侧栏：BitNet b1.58

BitNet b1.58 把 BitLinear 权重约束为经缩放的三值集合 \(\{-1,0,1\}\)，并从头训练；名称中的 \(1.58\) 对应 \(\log_2 3\) 的近似值。**不要把它讲成“现成模型做一次 PTQ，就能直接压到该位宽”，也不要把这个理论编码量当作整个模型实际平均存储位宽。来源：Ma 等，arXiv:2402.17764，第 2 节。** ([arxiv.org](https://arxiv.org/html/2402.17764))

---

## 4. 数据格式：与“用哪种量化算法”是两条轴

| 格式 | 应该怎么讲 | 来源 |
|---|---|---|
| **INT4 / INT8** | 分别使用 4 位、8 位整数编码；加上 scale、zero-point 才得到实数含义。均匀量化在一个组内具有等间距格点。 | **Jacob 等，第 2.1 节；AWQ 第 3 节。** ([arxiv.org](https://arxiv.org/pdf/1712.05877)) |
| **FP8 E4M3** | 1 个符号位、4 个指数位、3 个尾数字段位；与 E5M2 相比，更多位用于有效数字精度。 | **《FP8 Formats for Deep Learning》，arXiv:2209.05433，第 3 节、表 1。** ([arxiv.org](https://arxiv.org/pdf/2209.05433)) |
| **FP8 E5M2** | 1 个符号位、5 个指数位、2 个尾数字段位；动态范围更大，但有效数字精度更少。具体特殊值规则也属于格式定义。 | **同上，第 3 节、表 1。** ([arxiv.org](https://arxiv.org/pdf/2209.05433)) |
| **NF4** | 4 位索引对应一个非均匀码本，按正态分布分位数思路设计，再配合块缩放；不是“指数位和尾数位加起来等于四”的普通浮点格式。 | **QLoRA，arXiv:2305.14314，第 3 节、附录 E。** ([arxiv.org](https://arxiv.org/html/2305.14314)) |
| **MXFP4** | 每个元素是 FP4 E2M1；32 个元素共享一个 8 位 E8M0 scale。每个元素仍有自己的指数位，不是整组只剩一份指数信息。 | **OCP Microscaling Formats v1.0，第 5.2 节表 1、第 5.3.3 节、第 5.4.1 节表 7。** ([opencompute.org](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1.0-spec-final-pdf/)) |

### NF4 不等于“全部用四位计算”

QLoRA 冻结低位基座权重，训练 LoRA 参数；使用权重时，将低位存储表示反量化到计算类型。**原论文描述的典型计算类型是 BF16，因此“低位存储”与“低位乘法”必须分开说。来源：QLoRA 第 3 节。** ([arxiv.org](https://arxiv.org/html/2305.14314))

### MXFP4 的 scale 也占空间

**按 OCP 表 1 定义直接推算，不是性能实测：**

\[
\frac{32\times4+8}{32}
=
4.25\ \text{bit/element}.
\]

这还没有计入额外对齐、布局等开销，因此不能把 MXFP4 的完整存储开销严格写成每元素 4 位。([opencompute.org](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1.0-spec-final-pdf/))

### gpt-oss：具体是哪些权重使用 MXFP4

官方 README 明确写的是：**MoE 层的线性投影权重使用 MXFP4，其他张量为 BF16，并建议激活使用 BF16**；同时说明模型后训练包含 MoE 权重的 MXFP4 量化。不要写成“整个 gpt-oss 的所有权重、激活都用 FP4”。**来源：`openai/gpt-oss` README 的 Highlights、Precision format。** ([github.com](https://github.com/openai/gpt-oss))

### DeepSeek-V3：FP8 训练中的细粒度缩放

**DeepSeek-V3 Technical Report，arXiv:2412.19437v2，第 3.3.2 节、图 7**给出的前向粒度是：

- 激活：\(1\times128\)，即每个 token、每连续一组输入通道单独缩放。
- 权重：\(128\times128\)，即输入通道与输出通道组成的二维块。
- 量程通过在线统计块内最大绝对值确定。

这不等于“整个训练过程全是 FP8”：主权重、梯度及部分敏感算子保留更高精度。**来源：同报告第 3.3.1—3.3.3 节。** ([arxiv.org](https://arxiv.org/html/2412.19437v2))

---

## 5. 可做交互图的两个算例

**这一节的所有输入和数字均为自建示意数据及本次脚本计算，不是任何论文的模型实测结果。**

### 5.1 八个权重：看到“重要的不是权重大，而是误差乘上输入以后多大”

使用：

\[
W=
\begin{bmatrix}
0.12&-0.35&0.90&-1.00&0.25&0.55&-0.70&0.40
\end{bmatrix}.
\]

设置八条校准输入：第一个输入通道的幅度始终为 \(16\)，其余通道为 \(\pm1\)。符号采用互相正交的模式，避免仅靠某一条输入上的偶然误差抵消制造效果。具体 \(X\) 在脚本输出中完整列出。

使用三位**对称窄范围**量化：

\[
q\in\{-3,-2,-1,0,1,2,3\},
\qquad
\Delta=\frac{\max|W|}{3}.
\]

这是三位存储、七个使用中的编码，一个编码空置。AWQ 式缩放只搜索：

\[
\alpha\in\{0,\;0.25,\;0.5,\;0.75,\;1\}.
\]

**这不是完整官方 AWQ 复现**：没有实现其全部量化、裁剪和模型层融合流程，只演示“缩放—量化—反向缩放”的机制。

结果：

| 方案 | 第一个通道缩放 | 量化步长 | 输出误差 \(\|WX-\hat Y\|_F\) |
|---|---:|---:|---:|
| RTN，\(\alpha=0\) | 1 | 0.333333 | 5.457317 |
| AWQ 式，\(\alpha=0.25\) | 2 | 0.333333 | 2.179725 |
| AWQ 式，\(\alpha=0.5\) | 4 | 0.333333 | 1.744859 |
| AWQ 式，\(\alpha=0.75\) | 8 | 0.333333 | **0.585074** |
| AWQ 式，\(\alpha=1\) | 16 | 0.640000 | 1.701529 |

其中：

\[
\hat Y_{\mathrm{RTN}}=Q(W)X,
\qquad
\hat Y_{\mathrm{AWQ式}}=Q(WS)S^{-1}X.
\]

本例最有解释力的两步：

1. RTN 把第一个权重 \(0.12\) 量化成零，但它乘的是幅度较大的输入。
2. 缩放为 \(8\) 时，\(0.12\times8=0.96\)，量化成 \(1\)，除回来是 \(0.125\)，有效误差明显减小。
3. 继续把缩放拉到 \(16\)，步长变大，其他通道变粗，整体误差反而回升。

**建议交互同时显示：原权重、缩放后权重、整数编码、除回缩放后的有效权重、各输入上的输出误差。不能只画权重柱子越来越接近。**

### 5.2 两列 GPTQ：补偿不是把结果“变回完全一样”

设：

\[
W=\begin{bmatrix}0.4&0.4\end{bmatrix},
\qquad
X=
\begin{bmatrix}
1&0\\
1&1
\end{bmatrix},
\qquad
WX=\begin{bmatrix}0.8&0.4\end{bmatrix}.
\]

这里固定量化步长为 \(1\)，不重新搜索量程。

\[
H=2XX^\mathsf T=
\begin{bmatrix}
2&2\\
2&4
\end{bmatrix},
\qquad
H^{-1}=
\begin{bmatrix}
1&-0.5\\
-0.5&0.5
\end{bmatrix}.
\]

第一列从 \(0.4\) 量化为零，其误差为 \(e_1=0.4\)。给第二列的补偿为：

\[
\delta w_2
=
-\frac{0.4}{1}(-0.5)
=
0.2.
\]

所以未量化的第二个权重从 \(0.4\) 变成 \(0.6\)。

| 状态 | 权重 | 输出 | 输出误差 |
|---|---|---|---:|
| 第一列量化，不补偿 | \([0,\;0.4]\) | \([0.4,\;0.4]\) | 0.400000 |
| 第一列量化，补偿第二列 | \([0,\;0.6]\) | \([0.6,\;0.6]\) | 0.282843 |
| 两列独立 RTN | \([0,\;0]\) | \([0,\;0]\) | 0.894427 |
| 补偿后再量化第二列 | \([0,\;1]\) | \([1,\;1]\) | **0.632456** |

不用 Hessian 也能解释中间一步：第一列固定为零后，第二个权重为 \(t\)，要最小化

\[
(t-0.8)^2+(t-0.4)^2,
\]

最优值就是 \(t=0.6\)。**补偿减少的是校准输入上的平方误差，不保证消灭误差，也不保证每一条样本的误差都下降。**

### 5.3 实际执行的完整脚本

执行方式为 `python3 -I -c '…以下代码…'`，只使用标准库，不写文件：

```python
from math import sqrt

def norm(v):
    return sqrt(sum(a * a for a in v))

def output(w, x):
    return [sum(w[j] * x[j][t] for j in range(len(w)))
            for t in range(len(x[0]))]

def error(a, b):
    return norm([u - v for u, v in zip(a, b)])

def fmt(v):
    return "[" + ", ".join(f"{a:.6f}" for a in v) + "]"

# 3-bit storage, symmetric narrow range: -3,...,3; one code unused.
# Python round uses ties-to-even.
def quantize(v, delta=None):
    if delta is None:
        delta = max(abs(a) for a in v) / 3
    assert delta > 0
    q = [max(-3, min(3, round(a / delta))) for a in v]
    return delta, q, [delta * a for a in q]

# Example A: one output row, eight input channels, eight samples.
w = [0.12, -0.35, 0.90, -1.00, 0.25, 0.55, -0.70, 0.40]
h = [[1]]
while len(h) < 8:
    h = [r + r for r in h] + [r + [-a for a in r] for r in h]
x = [[(16 if j == 0 else 1) * a for a in h[j]]
     for j in range(8)]
sx = [sum(abs(a) for a in row) / len(row) for row in x]
reference = output(w, x)
print("A: W =", fmt(w))
print("A: X rows =")
for row in x:
    print(row)
print("A: s_X =", fmt(sx))
print("A: reference Y =", fmt(reference))
print("alpha s_first delta output_L2")
records = []
for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
    s = [a ** alpha for a in sx]
    ws = [a * b for a, b in zip(w, s)]
    xs = [[a / s[j] for a in row] for j, row in enumerate(x)]
    assert error(output(ws, xs), reference) < 1e-12
    delta, q, wq = quantize(ws)
    effective_w = [a / b for a, b in zip(wq, s)]
    predicted = output(wq, xs)
    loss = error(reference, predicted)
    records.append((loss, alpha, q, effective_w, predicted))
    print(f"{alpha:.2f} {s[0]:.6f} {delta:.6f} {loss:.6f}")
best = min(records, key=lambda r: r[0])
for label, record in [("RTN", records[0]), ("AWQ-style", best)]:
    loss, alpha, q, effective_w, predicted = record
    print(label, "alpha =", f"{alpha:.2f}", "codes =", q)
    print(label, "effective W =", fmt(effective_w))
    print(label, "Y =", fmt(predicted))
    print(label, "weight_L2 =", f"{error(w, effective_w):.6f}",
          "output_L2 =", f"{loss:.6f}")

# Example B: fixed delta=1; no damping, clipping or group search.
w2 = [0.4, 0.4]
x2 = [[1.0, 0.0], [1.0, 1.0]]
h2 = [[2 * sum(a * b for a, b in zip(u, v)) for v in x2]
      for u in x2]
a, b = h2[0]
c, d = h2[1]
det = a * d - b * c
hinv = [[d / det, -b / det], [-c / det, a / det]]
q0 = quantize(w2, delta=1.0)[2][0]
e0 = w2[0] - q0
update = -e0 * hinv[0][1] / hinv[0][0]
compensated = [q0, w2[1] + update]
final = quantize(compensated, delta=1.0)[2]
rtn = quantize(w2, delta=1.0)[2]
reference2 = output(w2, x2)
print("B: H =", h2, "H_inv =", hinv)
print("B: compensation to second weight =", f"{update:.6f}")
print("B: reference Y =", fmt(reference2))
for label, weights in [
    ("first column, no compensation", [q0, w2[1]]),
    ("first column, with compensation", compensated),
    ("final RTN", rtn),
    ("final GPTQ-style", final),
]:
    pred = output(weights, x2)
    print(label, "W =", fmt(weights), "Y =", fmt(pred),
          "output_L2 =", f"{error(reference2, pred):.6f}")
assert error(reference2, output(final, x2)) < error(reference2, output(rtn, x2))
```

实际输出：

```text
A: W = [0.120000, -0.350000, 0.900000, -1.000000, 0.250000, 0.550000, -0.700000, 0.400000]
A: X rows =
[16, 16, 16, 16, 16, 16, 16, 16]
[1, -1, 1, -1, 1, -1, 1, -1]
[1, 1, -1, -1, 1, 1, -1, -1]
[1, -1, -1, 1, 1, -1, -1, 1]
[1, 1, 1, 1, -1, -1, -1, -1]
[1, -1, 1, -1, -1, 1, -1, 1]
[1, 1, -1, -1, -1, -1, 1, 1]
[1, -1, -1, 1, -1, 1, 1, -1]
A: s_X = [16.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000]
A: reference Y = [1.970000, 2.770000, 2.770000, 1.170000, 0.970000, 5.570000, 0.570000, -0.430000]
alpha s_first delta output_L2
0.00 1.000000 0.333333 5.457317
0.25 2.000000 0.333333 2.179725
0.50 4.000000 0.333333 1.744859
0.75 8.000000 0.333333 0.585074
1.00 16.000000 0.640000 1.701529
RTN alpha = 0.00 codes = [0, -1, 3, -3, 1, 2, -2, 1]
RTN effective W = [0.000000, -0.333333, 1.000000, -1.000000, 0.333333, 0.666667, -0.666667, 0.333333]
RTN Y = [0.333333, 1.000000, 1.000000, -1.000000, -1.000000, 3.666667, -1.666667, -2.333333]
RTN weight_L2 = 0.225364 output_L2 = 5.457317
AWQ-style alpha = 0.75 codes = [3, -1, 3, -3, 1, 2, -2, 1]
AWQ-style effective W = [0.125000, -0.333333, 1.000000, -1.000000, 0.333333, 0.666667, -0.666667, 0.333333]
AWQ-style Y = [2.333333, 3.000000, 3.000000, 1.000000, 1.000000, 5.666667, 0.333333, -0.333333]
AWQ-style weight_L2 = 0.190824 output_L2 = 0.585074
B: H = [[2.0, 2.0], [2.0, 4.0]] H_inv = [[1.0, -0.5], [-0.5, 0.5]]
B: compensation to second weight = 0.200000
B: reference Y = [0.800000, 0.400000]
first column, no compensation W = [0.000000, 0.400000] Y = [0.400000, 0.400000] output_L2 = 0.400000
first column, with compensation W = [0.000000, 0.600000] Y = [0.600000, 0.600000] output_L2 = 0.282843
final RTN W = [0.000000, 0.000000] Y = [0.000000, 0.000000] output_L2 = 0.894427
final GPTQ-style W = [0.000000, 1.000000] Y = [1.000000, 1.000000] output_L2 = 0.632456
```

---

## 6. 一句话说穿，以及现有文案审查

### 6.1 可作为页面摘要的“本质句”

| 对象 | 建议的一句话 |
|---|---|
| **量化** | **用更少的位表示权重、激活或缓存，以节省存储和数据搬运；关键是让表示误差尽量不改变模型的有效计算。** |
| **PTQ 与 QAT** | **PTQ 在已有模型上寻找合适的低精度表示，QAT 则把量化误差放进训练前向，让可训练参数学会适应它。** |
| **GPTQ** | **每固定一列低位权重，就利用输入通道的相关性调整其余权重，尽量补回这一层的输出误差。** |
| **AWQ** | **根据校准激活给输入通道调整尺度，让输出更敏感的通道获得更细的有效权重格点，再搜索整体误差较小的缩放。** |
| **SmoothQuant** | **把激活通道过大的尺度转移一部分给权重，在全精度计算等价的前提下，让两边都更容易量化。** |

**这些句子的机制依据分别见 Jacob 等第 2 节、LLM-QAT 第 2 节、GPTQ 第 3—4 节、AWQ 第 3.2 节、SmoothQuant 第 4 节；它们是供页面使用的概括，不是论文原文引语。** ([arxiv.org](https://arxiv.org/pdf/1712.05877))

### 6.2 按严重程度审查现有文字

#### 高优先级：`src/data/essence.ts:49`，把条件性结论写成了普遍保证

现有表述：

> **“放大后这些权重的相对误差约缩小到 1/s，而量化步长基本不变”**

问题：

- 步长由缩放后的组内范围决定，不保证基本不变。
- 即使步长不变，每个权重的实际舍入误差也不保证按固定比例下降。
- 需要区分**误差上界或统计近似**与**每个具体数的误差**。
- AWQ 论文自己的表 2 就说明，过度缩放可能损害其他通道及整体效果。([arxiv.org](https://arxiv.org/html/2306.00978v5))

建议改为：

> **“在没有裁剪、且组内步长没有同比增大的情况下，放大再反向缩放能减小这些通道的有效量化步长；放大过多也可能让其他通道更难量化，所以要在校准数据上搜索。”**

#### 高优先级：同一行，“激活值大的少数通道最重要”过于绝对

现有表述：

> **“激活值大的少数通道最重要”**

更准确的是：**AWQ 用激活幅度作为量化敏感性的代理指标。**这是论文的经验观察与方法选择，不是适用于所有层、所有模型的通道重要性定理。论文第 3.1 节也将相关解释写成 hypothesis。([arxiv.org](https://arxiv.org/html/2306.00978v5))

建议改为：

> **“AWQ 根据校准输入的激活幅度，识别值得优先保护的输入通道。”**

#### 中优先级：同一行，量化的定义只涵盖了权重

现有表述：

> **“量化是用更少的位数存权重”**

用于“权重量化”小节可以；作为整个量化页面的本质句，范围太窄。SmoothQuant 包含激活量化，LLM-QAT 还包含 KV cache。建议改成“表示权重、激活或缓存”，并把节省存储、带宽与计算加速的条件分开说明。([arxiv.org](https://arxiv.org/html/2211.10438))

#### 中优先级：`src/data/parts.ts:151`，“取值种类”混淆编码与实数

现有表述：

> **“权重从 16 位压到 4 位，每个数从 65,536 种取值变成 16 种。”**

数学上，\(2^{16}=65\,536\)、\(2^4=16\) 计算没问题，但：

- 位模式数量不等于不同的有限实数数量；浮点格式包含特殊编码。
- 四位整数编码要配合 scale、zero-point 解码，不是整个模型只允许使用同一套实数值。
- 某些对称窄范围量化还会留一个编码不用。**仿射解码和对称量化约定见前述一手来源。** ([arxiv.org](https://arxiv.org/pdf/1712.05877))

更适合的提问：

> **“每个权重只用少量比特选一个近似值，为什么模型还能工作？哪些误差最值得避免？”**

若必须保留位宽：

> **“权重从 16 位表示压到 4 位编码，每组只能选少量格点。怎样选，才能少改变模型的输出？”**

#### 中优先级：`src/data/parts.ts:129`，缓存缩小比例缺少基准和开销条件

现有表述：

> **“K、V 用 FP8 或 FP4 存，缓存再小一半或四分之三”**

按元素载荷计算，这对应**从 16 位基线出发**的理论比例；但实际缓存还有 scale、布局、对齐等开销，也要有相应精度与内核支持。MXFP4 的共享 scale 就是一个直接反例：实际表示成本不止元素本身的位数。([opencompute.org](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1.0-spec-final-pdf/))

建议改为：

> **“降低 K、V 的存储位宽，可以进一步减少缓存；具体省多少，还要计入缩放等元数据，并验证精度与内核支持。”**

#### 低优先级：`src/data/gists.ts:41`，数字正确，机制措辞可更严谨

这段中的 **OPT-175B、WikiText2、全精度 8.34、RTN 10.54、GPTQ 8.37** 均与 **GPTQ 表 3** 一致；“使用相同格点”的说法也得到第 5 节支持，**不应判成事实错误**。([arxiv.org](https://arxiv.org/pdf/2210.17323))

可小修三处：

- “抵消误差”改成 **“尽量补偿校准输入上的输出误差”**，避免暗示完全恢复。
- “每行一个缩放”补成 **“每行一组非对称量化参数”**，包含 zero-point。
- “四舍五入”改成 **“取最近格点”**，避免暗示一种固定的中点舍入规则。

**总体建议：保留现有 GPTQ 结果作为页面的真实证据，把 AWQ 的有条件误差分析作为交互重点；尤其让读者亲眼看到“缩放过大，效果会反而变差”。**
280,630
