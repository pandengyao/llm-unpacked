# 输出层有多少参数，和输入表共用能省多少。
# 数字来自各模型公开的 config.json 字段（vocab_size、hidden_size、tie_word_embeddings），
# 以及 MoE 模型 README 里写的总参数。只做乘法，不用框架。
# 用法：python3 -I lm_head_params.py
import json

def emb(vocab, d):
    return vocab * d

def show(name, vocab, d, tie, total=None, note=''):
    e = emb(vocab, d)
    print(f'{name}')
    print(f'  词表 {vocab:,} × 隐藏 {d:,} = {e/1e6:.2f}M 参数（一张表）')
    if tie:
        print(f'  输入表和输出头共用一张：只算一份 {e/1e6:.2f}M')
    else:
        print(f'  输入表和输出头各一张：{2*e/1e6:.2f}M')
    if total:
        print(f'  占 {total} 个总参数的 {e*(1 if tie else 2)/total*100:.1f}%')
    if note:
        print(f'  {note}')
    print()

# Qwen3-0.6B-Base：config.json 的 vocab_size 151936、hidden_size 1024、tie_word_embeddings true
show('Qwen3-0.6B（tie_word_embeddings = true）', 151936, 1024, True, 0.6e9)
# Qwen3.8-Flash-Next：README 写 Token Embedding 248320、Hidden 2560，总参数 125B（n-gram 表另算）
show('Qwen3.8-Flash-Next（非 MoE 的主体 125B）', 248320, 2560, False, 125e9,
     'config 的 tie_word_embeddings 为 false；125B 不含 51B 的 n-gram 表和 4B 的 MTP')
# DeepSeek-V3：config 的 vocab_size 129280、hidden 7168、tie_word_embeddings false（README 未写共用）
show('DeepSeek-V3', 129280, 7168, False, 671e9)

# 一张 151936 × 1024 的 BF16 表有多大
print('Qwen3-0.6B 一张表在 BF16 下的字节数: %.2f GB' % (151936*1024*2/1e9))
