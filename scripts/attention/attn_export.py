# 导出 attention / MHA / attention-sink 三页的交互图数据，并打印正文用到的统计数字。
# 模型：Qwen3-0.6B-Base（Qwen/Qwen3-0.6B-Base，28 层，16 个 query 头，8 组 KV，head_dim 128），float32，transformers 5.17，eager 注意力。
# 数据：WikiText-2 raw 测试集（Salesforce/wikitext，wikitext-2-raw-v1 的 test parquet）前 512 个 token。
# 句子前面加一个 <|endoftext|>（Qwen3 预训练时文档之间的分隔符），当作开头：sink 落在它身上，句子里的 8 个词各占一列。
# 统计部分用 WikiText-2 原文，不加开头标记（和 GQA 页 scripts/gqa/ 的口径一致：第 0 个 token 就是原文第一个 token）。
# 用法：python3 -I attn_export.py <模型目录> <test.parquet> <输出 json>
import sys, json, math, torch
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer

md, dp, outp = sys.argv[1], sys.argv[2], sys.argv[3]
tok = AutoTokenizer.from_pretrained(md)
m = AutoModelForCausalLM.from_pretrained(md, dtype=torch.float32, attn_implementation='eager').eval()
H, D, dm, NL = m.config.num_attention_heads, m.config.head_dim, m.config.hidden_size, m.config.num_hidden_layers

cap = {}
for i in range(NL):
    m.model.layers[i].self_attn.q_proj.register_forward_hook(lambda mo, inp, out, i=i: cap.__setitem__(i, inp[0].detach()))

def causal(T):
    return torch.triu(torch.full((T, T), float('-inf')), 1)

def run(ids):
    cap.clear()
    with torch.no_grad():
        o = m(ids, output_attentions=True)
    return o.attentions

# ---- 1) 8 个词的句子：给交互图 ----
text = '我昨天在书店买了一本小说'
ids = tok(text, return_tensors='pt').input_ids
ids = torch.cat([torch.tensor([[tok.convert_tokens_to_ids('<|endoftext|>')]]), ids], 1)
toks = [tok.decode([i]) for i in ids[0].tolist()]
att = run(ids)
T = ids.shape[1]
LAYERS = [0, 2, 5, 20]            # 从 0 数
layers = []
for L in LAYERS:
    h = cap[L][0]
    Wraw = torch.softmax((h @ h.T) / math.sqrt(dm) + causal(T), -1)
    Wh = att[L][0]
    layers.append({
        'layer': L,                       # 从 0 数；页面写“第 L+1 层”
        'raw': [round(float(x), 4) for x in Wraw[-1]],
        'avg': [round(float(x), 4) for x in Wh.mean(0)[-1]],
        'heads': [[round(float(x), 4) for x in Wh[i, -1]] for i in range(H)],
    })
# ---- 2) 512 个 token 的统计 ----
txt = '\n'.join(t for t in pd.read_parquet(dp)['text'].tolist() if t.strip())
ids2 = tok(txt, return_tensors='pt').input_ids[0][:512][None]
T2 = ids2.shape[1]
att2 = run(ids2)
stats = []
for L in range(NL):
    h = cap[L][0]
    Wraw = torch.softmax((h @ h.T) / math.sqrt(dm) + causal(T2), -1)
    Wh = att2[L][0]                       # [H, T, T]
    pos = torch.arange(1, T2)             # 第 0 个位置只能看自己，不算
    raw_top = float((Wraw.argmax(-1)[1:] == pos).float().mean())
    qkv_top = float((Wh.argmax(-1)[:, 1:] == pos[None]).float().mean())
    sink0 = float(Wh[:, 8:, 0].mean())        # 位置 8 以后，各头分给第 0 个 token 的权重均值
    sink4 = float(Wh[:, 8:, :4].sum(-1).mean())
    stats.append({'layer': L, 'raw_self_top': round(raw_top, 4), 'qkv_self_top': round(qkv_top, 4),
                  'sink0': round(sink0, 4), 'sink4': round(sink4, 4)})
mean_sink0 = sum(s['sink0'] for s in stats) / NL
print('tokens', toks)
print('layer  raw_self_top  qkv_self_top(头×位置)  分给第0个token  分给前4个token')
for s in stats:
    print(f"{s['layer']+1:>3}   {s['raw_self_top']:.3f}        {s['qkv_self_top']:.3f}               {s['sink0']:.3f}          {s['sink4']:.3f}")
print('28 层平均：分给第 0 个 token', round(mean_sink0, 3))
json.dump({'model': 'Qwen3-0.6B-Base', 'text': text, 'tokens': toks, 'layers': layers, 'stats': stats,
           'n_tokens_stats': T2}, open(outp, 'w'), ensure_ascii=False)
