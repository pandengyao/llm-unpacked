# 输出层（词表 × 隐藏维度）在几个模型里占多少参数、占每个 token 多少矩阵乘法。
# 词表和隐藏维度取自各模型 config.json（vocab_size、hidden_size、tie_word_embeddings）；总参数、激活参数取自 README，
# Qwen3-0.6B 的总参数由 safetensors 文件头逐个张量数出来（传入模型目录时）。
# “每个 token 的矩阵乘法”按“每个 token 乘过的权重个数”估算：稠密模型 = 总参数 − 只查表的输入表；
# MoE = README 的激活参数。不算注意力打分（q·k）和查表本身。
# 用法：python3 -I lm_head_share.py [Qwen3-0.6B-Base 的模型目录]
import json
import pathlib
import struct
import sys


def count_safetensors(d):
    n = 0
    for f in pathlib.Path(d).glob('*.safetensors'):
        with open(f, 'rb') as fh:
            h = json.loads(fh.read(struct.unpack('<Q', fh.read(8))[0]))
        for k, v in h.items():
            if k != '__metadata__':
                p = 1
                for s in v['shape']:
                    p *= s
                n += p
    return n


q06 = count_safetensors(sys.argv[1]) if len(sys.argv) > 1 else 596_049_920
print(f'Qwen3-0.6B-Base safetensors 里的参数个数 {q06:,}')

# (名字, vocab, hidden, tie, 总参数, 激活参数或 None, 出处)
M = [
    ('Qwen3-0.6B', 151936, 1024, True, q06, None, 'safetensors 逐个数'),
    ('Gemma 4 31B', 262144, 5376, True, 30.7e9, None, 'README：30.7B（含约 550M 视觉编码器）'),
    ('Qwen3.8-27B', 248320, 5120, False, 27e9, None, 'README：27B'),
    ('gpt-oss-120b', 201088, 2880, False, 117e9, 5.1e9, 'README：117B，激活 5.1B'),
    ('DeepSeek-V3', 129280, 7168, False, 671e9, 36.6e9, 'README_WEIGHTS：671B，激活 36.6B（含 0.9B 输出头）'),
]
for name, v, h, tie, tot, act, src in M:
    t = v * h
    tables = t if tie else 2 * t
    mm = act if act else tot - (0 if tie else t)  # 稠密：共用时那张表既查表又当输出层，都算进去；不共用时去掉只查表的输入表
    print(f'{name:14s} 一张表 {t / 1e6:8.1f}M  {"共用" if tie else "各一张"}，表占总参数 {tables / tot * 100:5.2f}%  '
          f'输出层占每个 token 矩阵乘法约 {t / mm * 100:5.1f}%  若{"不共用多出" if tie else "共用能省"} {t / tot * 100:5.2f}%  [{src}]')
