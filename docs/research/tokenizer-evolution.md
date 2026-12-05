# Tokenizer 演化页依据

## 内容与资料

- [Gage 的原文](https://jacobfilipp.com/DrDobbs/articles/CUJ/1994/9402/gage/gage.htm) 使用相邻字节对做数据压缩。[Sennrich 等](https://aclanthology.org/P16-1162.pdf) 将它改用于词内字符片段。教学语料省略词尾标记，按词频加权，平局取语料中先出现的对。
- [早期 WordPiece](https://research.google/pubs/japanese-and-korean-voice-search/) 与 [GNMT](https://arxiv.org/pdf/1609.08144) 支持历史叙述。[BERT 编码源码](https://github.com/google-research/bert/blob/master/tokenization.py) 提供最长前缀、续接前缀和整段未知项的判定。
- [Unigram 论文](https://aclanthology.org/P18-1007.pdf) 区分最佳路径与全部切分的边缘似然。[SentencePiece](https://aclanthology.org/D18-2012/) 支持多个算法，规范化和 [字节回退](https://github.com/google/sentencepiece/blob/master/src/sentencepiece_model.proto) 均由配置决定。
- [GPT-2 原编码器](https://github.com/openai/gpt-2/blob/master/src/encoder.py) 区分预切分、字节映射、合并和查 ID。[tiktoken 配置](https://github.com/openai/tiktoken/blob/main/tiktoken_ext/openai_public.py) 提供三种公开编码与词表校验值。同文本比较统一按 UTF-8 字节跨度对齐。
- [ByT5](https://arxiv.org/abs/2105.13626) 直接读字节。[BLT](https://arxiv.org/abs/2412.09871) 用预测熵确定字节组的边界。

## 数据复现

`python3 scripts/tokenizer/evolution_data.py` 使用公开的 tiktoken 词表生成 `src/data/tokenizer-evolution.json`。GPT-2 的预切分段采用公开正则，生成时校验每段的 token 拼接与整句编码一致。微笑 emoji 的真实合并轨迹另用 GPT-2 原始合并表核对。原有 Qwen3 整句图、规则数曲线、权重矩阵和工作台继续采用各自已固定的数据来源。
