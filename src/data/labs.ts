export const labs = [
  {
    id: 'attention', title: 'Attention 实验', question: 'Q、K、V 里的一个数变了，哪些结果会跟着变？',
    mode: '浏览器矩阵计算 · 示例输入',
    goal: '打开因果遮罩，检查未来位置的权重。再只改一个 V，比较权重和最终输出。',
    scope: '单头、三个查询和三个键，输出值向量为二维。输入为手工示例，运算使用浏览器 FP64，显示值经过舍入。可以关掉缩放做对照。模型的线性投影、多头拼接和训练留给正文。',
    formula: 'A=\\operatorname{softmax}_{\\mathrm{row}}(QK^{\\top}/\\sqrt{d_k}+M), \\quad O=AV',
    check: '改变 V 的一个值，注意力权重会变吗？', conclusion: '权重由 Q、K、缩放和遮罩确定。V 只参与最后的加权求和。每行权重和为 1，遮罩位置的权重为 0。',
    related: [{ topic: 'attention', label: 'Q、K、V 为什么分开' }, { topic: 'attention-scaling', label: '为什么用平方根缩放' }],
  },
  {
    id: 'kv-cache', title: 'KV Cache 实验', question: '生成下一个 token 时，缓存里到底多了什么？',
    mode: '未训练的教学模型 · 容量按逻辑载荷估算',
    goal: '逐步生成，检查首个输出出现时哪些位置已经写入。再换一个不匹配的前缀，核对写入次数和最终 logits。',
    scope: '用一层、4 个 Q 头的未训练因果模型做确定性生成。浏览器 FP64 执行，容量按指定存储位宽估算。前缀只比较同一模型和配置下的 token ID，独立分块口径忽略跨请求物理共享、量化元数据与运行时工作区。',
    formula: 'M_{\\mathrm{KV}}=2BTLh_{\\mathrm{KV}}d_{\\mathrm{head}}\\,s',
    check: '保持其他条件不变，KV 头减半会怎样？', conclusion: '逻辑载荷减半，块数量仍由序列长度和块大小确定。前缀命中改变预填充需要重新算的位置数，同一模型下不会改变词表 logits。',
    related: [{ topic: 'kv-cache', label: '为什么只缓存 K 和 V' }, { topic: 'paged-attention', label: '逻辑块如何映射到物理块' }, { topic: 'radix-attention', label: '服务端如何匹配前缀' }],
  },
  {
    id: 'moe', title: 'MoE 实验', question: '一个 token 选中专家以后，数据怎样过去、怎样回来？',
    mode: '教学路由 · 通信量按向量载荷估算',
    goal: '逐项查看一个 token 的分数、Top-K 权重和返回向量。提高路由偏向，观察负载最重的专家。',
    scope: '手工设置确定性线性路由器和二维输入。专家是带 ReLU 的两矩阵网络，运算使用 FP64。通信表按每条跨卡分配传一个二维向量估算，向量按 BF16 计，不合并同一 GPU 的多条分配。未模拟协议、重叠、分片或实测耗时。',
    formula: 'y_t=\\sum_{e\\in\\mathrm{TopK}(r_t)}\\frac{\\exp(r_{t,e})}{\\sum_{j\\in\\mathrm{TopK}(r_t)}\\exp(r_{t,j})}E_e(x_t)',
    check: 'Top-K 不变时，一个专家收得更多，能说明总算量增加吗？', conclusion: '本例没有丢弃或填充，专家总分配数始终是 token 数乘 Top-K。更多分配集中在少数专家会提高峰值负载，跨卡数量还取决于专家与 token 所在的卡。',
    related: [{ topic: 'moe', label: '专家怎样增加总参数' }, { topic: 'moe-routing', label: '真实模型怎样平衡负载' }, { topic: 'expert-parallel', label: '专家并行的通信代价' }],
  },
  {
    id: 'scheduling', title: '推理调度实验', question: '一条请求结束后，空出来的批次槽位什么时候能补上？',
    mode: '离散事件模拟 · 时间由模拟计算',
    goal: '保持请求不变，切换静态与连续批处理。追踪第一个排队请求入批的时刻，比较 TTFT 和 P95 延迟。',
    scope: '单 GPU、先进先出、离散事件模型。每轮耗时是自定函数，以整数微秒计算，再显示为毫秒。时间线来自事件记录，KV 是 BF16 逻辑载荷。未计抢占、缓存复用、实际分块预留和 GPU 内核。指标是模拟结果。',
    formula: 't_{\\mathrm{batch}}=0.6+0.12P+\\mathbf{1}_{D>0}(1.2+0.3(D-1))\\quad\\mathrm{ms}',
    check: '连续批处理可以在一个 GPU 批次执行到一半时插入请求吗？', conclusion: '此处只有批次边界能调度。较短的预填充分块创造更多边界，也会多付每批固定开销。按时间线核对哪条请求受益。',
    related: [{ topic: 'continuous-batching', label: '连续批处理的具体机制' }, { topic: 'chunked-prefill', label: '为什么要切分预填充' }, { topic: 'pd-disaggregation', label: '预填充与解码何时分离' }],
  },
  {
    id: 'next-token', title: '从提示词到下一个 token', question: '一个字符串怎样变成下一词的概率分布？',
    mode: '未训练的单层 Transformer · 浏览器前向计算',
    goal: '输入「我想读一本书」，逐步追踪最后一个位置。改变采样温度，检查 logits 和采样概率分别怎样变化。',
    scope: '小词表最长匹配分词，未知字符同一 ID。固定的未训练权重、加法位置向量、一层因果 Transformer、4 个注意力头、隐藏维度 8、ReLU FFN。输入表和输出头共用，运算用浏览器 FP64。生成词用于说明计算。实际模型通常使用学习得到的参数、更大词表和更多层。',
    formula: 'p_i=\\frac{\\exp(z_i/\\tau)}{\\sum_{j\\in V_{\\mathrm{reg}}}\\exp(z_j/\\tau)}, \\quad i\\in V_{\\mathrm{reg}},\\;\\tau>0',
    check: '只改变温度，模型的 logits 会变化吗？', conclusion: '温度在输出投影之后作用于采样，提示和模型参数固定时 logits 不变。温度为 0 直接选最大 logit。温度大于 0 时用累计概率接收同一个抽样数。',
    related: [{ topic: 'tokenizer', label: '真实 BPE 怎样分词' }, { topic: 'lm-head', label: '输出层怎样投影到词表' }, { topic: 'sampling', label: '温度、截断与采样' }],
  },
] as const;

export const labHref = (base: string, id: (typeof labs)[number]['id']) => base + 'labs/' + id + '/';
