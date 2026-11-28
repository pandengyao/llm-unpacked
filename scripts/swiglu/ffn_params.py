# SwiGLU 的 2/3 从哪来：普通 FFN 两块矩阵 d×d_ff + d_ff×d，SwiGLU 三块 d×d_ff（W、V 各一块）加 d_ff×d。
# 令两者参数量相等，解出 d_ff。只用标准库。
#
# 输入的数字全部来自公开 config：
# - Qwen3-0.6B-Base：hidden_size 1024，intermediate_size 3072（config.json 字段）
# - Llama 2：论文写 d_ff = (2/3)·4d（Touvron 等 2023，arXiv 2302.13971 §2.1）
# 用法：python3 -I ffn_params.py

D = 1024          # Qwen3-0.6B 的 hidden_size
FF = 3072         # Qwen3-0.6B 的 intermediate_size（它已经在用 SwiGLU）
tie = True


def relu_params(d, dff):
    return 2 * d * dff


def swiglu_params(d, dff):
    return 3 * d * dff


# 同理：同一参数预算下，SwiGLU 的中间宽度是 ReLU 的 2/3
dff_relu = FF
dff_equal_budget = 2 * dff_relu / 3
print(f'hidden d = {D}, ReLU FFN d_ff = {dff_relu}')
print(f'  参数量 2·d·d_ff        = {relu_params(D, dff_relu):,}')
print(f'同一预算下 SwiGLU 的 d_ff = {dff_equal_budget:.0f}（= 2/3 × {dff_relu}）')
print(f'  参数量 3·d·d_ff        = {swiglu_params(D, int(dff_equal_budget)):,}')
print()
# Llama 的写法：ReLU 版用 4d，SwiGLU 用 (2/3)·4d = 8d/3
for d in (4096, 7168):
    print(f'Llama 式：d = {d}，ReLU 4d = {4*d}，SwiGLU (2/3)·4d = {8*d/3:.0f}')
print()
# 反推：Qwen3-0.6B 的 3072 相当于 ReLU 版的多少
print(f'Qwen3-0.6B 的 d_ff = {FF}；换成参数量相同的 ReLU FFN，d_ff = {1.5*FF:.0f}')
