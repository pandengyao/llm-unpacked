# 对照组：每个位置只用最近 W 个 token 从头重算一遍（StreamingLLM 图 1(c) 的 “sliding window with re-computation”）。
# 每个窗口都从位置 0 开始编号，窗口里的第一个 token 自然成了这个窗口的“开头”，所以不受 sink 被挤掉的影响；
# 它和“开头 s + 最近 W − s”的差距，近似等于只靠窗口内 token 本来就会丢掉的信息。
# 和 sink_window_ppl.py 用同一段文本（WikiText-2 测试集前 T 个 token）、同样只统计位置 START 以后。
# 用法：python3 -I sink_recompute_ppl.py <模型目录> <test.parquet> <sink_window_ppl.py 的输出 json> [总长度=2048] [窗口=256]
#   结果写回那个 json 的 "recompute" 字段。
import sys, math, json, torch
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer

md, dp, jp = sys.argv[1], sys.argv[2], sys.argv[3]
T = int(sys.argv[4]) if len(sys.argv) > 4 else 2048
W = int(sys.argv[5]) if len(sys.argv) > 5 else 256
START = 512
tok = AutoTokenizer.from_pretrained(md)
m = AutoModelForCausalLM.from_pretrained(md, dtype=torch.float32, attn_implementation='sdpa').eval()
txt = '\n'.join(t for t in pd.read_parquet(dp)['text'].tolist() if t.strip())
ids = tok(txt, return_tensors='pt').input_ids[0][:T]

# 预测第 t 个 token（t = START..T-1）：输入是第 t-W .. t-1 个 token，看最后一个位置的输出
nll, n, B = 0.0, 0, 64
targets = list(range(START, T))
with torch.no_grad():
    for i in range(0, len(targets), B):
        ts = targets[i:i + B]
        x = torch.stack([ids[t - W:t] for t in ts])
        logits = m(x, logits_to_keep=1).logits[:, -1]   # 只算最后一个位置的 logits，省内存
        y = torch.tensor([int(ids[t]) for t in ts])
        nll += float(torch.nn.functional.cross_entropy(logits, y, reduction='sum')); n += len(ts)
ppl = math.exp(nll / n)
print(f'每步只用最近 {W} 个 token 重算：困惑度 {ppl:.2f}（{n} 个 token）')
d = json.load(open(jp))
d['recompute'] = {'window': W, 'ppl': round(ppl, 2)}
json.dump(d, open(jp, 'w'), ensure_ascii=False)
