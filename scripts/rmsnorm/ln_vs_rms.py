# LayerNorm 与 RMSNorm 的差别：只差「减不减均值」这一步。
#   LayerNorm(x) = (x − mean(x)) / std(x) · γ
#   RMSNorm(x)   = x / rms(x) · γ ,  rms(x) = sqrt(mean(x_i²))
# 依据：RMSNorm 论文（Zhang & Sennrich 2019，arXiv:1910.07467）§3 式 (2)(4)、§4.1 表 1、§4 末段
#   ——「当所有输入的均值为 0 时，RMSNorm 与 LayerNorm 完全相同」；表 1 里 RMSNorm 只有 re-scaling 不变性，
#   LayerNorm 还有 re-centering 不变性。
# 用法：python3 -I ln_vs_rms.py
import numpy as np

d = 16
u = np.array([-1.6, -0.9, -0.4, -0.1, 0.2, 0.5, 0.8, 1.1,
              -1.2, 0.35, 0.95, -0.55, 1.35, -0.2, 0.05, 0.7])   # 固定图案，均值 0、标准差 1
u = (u - u.mean()) / u.std()
print(f'固定图案 u：均值 {u.mean():+.3f}，标准差 {u.std():.3f}，范数 {np.linalg.norm(u):.3f}')

def ln(x, g=1.0):
    return (x - x.mean()) / x.std() * g

def rms(x, g=1.0):
    return x / np.sqrt(np.mean(x * x)) * g

print('\n== 1. 整体偏移 μ 原样加在每一维上：x = μ·1 + u')
print('   μ     LayerNorm 输出均值    RMSNorm 输出均值    RMSNorm 输出的标准差')
for mu in [0, 0.5, 1, 2, 4, 8]:
    x = mu + u
    print(f'  {mu:3.1f}        {ln(x).mean():+.3f}              {rms(x).mean():+.3f}               {rms(x).std():.3f}')
print('  LayerNorm 的输出和 μ 完全无关（减掉了均值）；RMSNorm 的输出随着 μ 变大，整体被推向正值、起伏被压扁。')
print('  μ=0 时两者输出逐项相同：', np.allclose(ln(u), rms(u)))

print('\n== 2. 一个离群分量：x = u，但第 0 维乘上 k 倍')
print('   k     LayerNorm 其余 15 维的标准差    RMSNorm 其余 15 维的标准差')
for k in [1, 2, 4, 8, 16, 64]:
    x = u.copy(); x[0] *= k
    print(f'  {k:4d}          {ln(x)[1:].std():.3f}                      {rms(x)[1:].std():.3f}')
print('  两种归一化都被离群分量吃掉大部分尺度；差别不在离群分量上，而在有没有减均值。')

print('\n== 3. 一组向量的角度：LayerNorm 与 RMSNorm 给出的方向差多少')
rng = np.random.default_rng(3)
bad = 0
for _ in range(5):
    x = rng.normal(size=8) + rng.choice([0, 3])    # 一半有偏移
    c = float(ln(x) @ rms(x) / (np.linalg.norm(ln(x)) * np.linalg.norm(rms(x))))
    print(f'  均值 {x.mean():+.2f}：两个输出方向的余弦 {c:+.4f}')
    bad += c < 0.99
print('  均值越大，两个方向差得越多；均值为 0 时完全一样。')

print('\n== 4. RMSNorm 论文的实验（表 2、表 3，RNNSearch 翻译，newstest2014 BLEU）')
print('   TensorFlow 版：Baseline 21.8，LayerNorm 22.3，RMSNorm 22.5')
print('   PyTorch 版：   Baseline 22.7，LayerNorm 23.2，RMSNorm 22.9')
print('   速度：论文摘要写「运行时间减少 7%–64%」；表 3 的 RNNSearch 上是 11.0%–34.0%。')
