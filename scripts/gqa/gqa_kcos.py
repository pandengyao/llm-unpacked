# 同一组里原本的两组 K（第 2i 和第 2i+1 组 KV 头，合并成 4 组时被平均的那两组）算出的 k 向量有多像：
# 每层取 512 个 token，算两组 k 在同一 token 上的余弦相似度，按 token 和组平均。
# 用法：python3 gqa_kcos.py <模型目录> <test.parquet>
import sys, torch, pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
md, dp = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained(md)
text = '\n'.join(t for t in pd.read_parquet(dp)['text'].tolist() if t.strip())
ids = tok(text, return_tensors='pt').input_ids[0][:512][None]
m = AutoModelForCausalLM.from_pretrained(md, dtype=torch.float32, attn_implementation='eager').eval()
KV, D = m.config.num_key_value_heads, m.config.head_dim
ks = {}
def hook(li):
    def f(mod, inp, out): ks[li] = out.detach()
    return f
for li, layer in enumerate(m.model.layers):
    layer.self_attn.k_proj.register_forward_hook(hook(li))
with torch.no_grad(): m(ids)
vals = []
for li in range(len(m.model.layers)):
    k = ks[li][0].view(-1, KV, D)          # [T, KV, D]，k_proj 的输出（k_norm、RoPE 之前）
    a, b = k[:, 0::2], k[:, 1::2]           # 被两两平均的那两组
    cos = torch.nn.functional.cosine_similarity(a, b, dim=-1).mean().item()
    vals.append(cos)
    print(f'layer {li + 1}: {cos:+.3f}')
print('min', round(min(vals), 3), 'max', round(max(vals), 3))
