"""RadixAttention 页交互图的数值（示意场景）。

一棵真正的基数树（radix tree）：边上存一段 token，没有分叉的一串合成一个节点；
插入时如果只和某条边共享一部分前缀，就把那条边拆成两段。
token 用“段名 × 长度”表示，长度是示意。生成出来的回答也插进树里（SGLang 论文 §3：
请求结束后保留提示和生成结果的缓存）。最后按 LRU 先淘汰最久没用的叶子。

运行：python3 -I scripts/radix-attention/radix_demo.py
"""

SEG = {'系统提示': 1200, '文档A': 3000, '文档B': 2500, '问题1': 40, '回答1': 300,
       '追问': 30, '问题2': 35, '问题3': 50, '另一个系统提示': 900, '问题4': 20}


def toks(parts):
    out = []
    for p in parts:
        out += [(p, i) for i in range(SEG[p])]
    return out


class Node:
    def __init__(self, key, parent):
        self.key, self.parent, self.kids, self.last = key, parent, {}, 0


root = Node([], None)
clock = 0


def match_insert(seq):
    """返回命中的 token 数，并把没命中的部分插进树里。"""
    global clock
    clock += 1
    node, i, hit = root, 0, 0
    while i < len(seq):
        child = node.kids.get(seq[i])
        if child is None:
            new = Node(seq[i:], node)
            new.last = clock
            node.kids[seq[i]] = new
            return hit
        k = 0
        while k < len(child.key) and i + k < len(seq) and child.key[k] == seq[i + k]:
            k += 1
        if k < len(child.key):           # 只共享了这条边的一部分：拆开
            mid = Node(child.key[:k], node)
            node.kids[seq[i]] = mid
            child.key = child.key[k:]
            child.parent = mid
            mid.kids[child.key[0]] = child
            child = mid
        child.last = clock
        hit += k
        i += k
        node = child
    return hit


def segs(key):
    names = []
    for name, _ in key:
        if not names or names[-1] != name:
            names.append(name)
    return '+'.join(names)


def show(node=root, depth=0):
    for c in node.kids.values():
        print('  ' * depth + f'- {segs(c.key)}（{len(c.key)}）')
        show(c, depth + 1)


reqs = [
    ['系统提示', '文档A', '问题1'],
    ['系统提示', '文档A', '问题2'],
    ['系统提示', '文档B', '问题3'],
    ['系统提示', '文档A', '问题1', '回答1', '追问'],
    ['另一个系统提示', '问题4'],
]
total = computed = 0
for n, r in enumerate(reqs, 1):
    seq = toks(r)
    # 第 1 条请求结束后，提示和生成的回答一起进树（一整串没有分叉，只占一个节点，同 SGLang 论文图 3 第 2 步）
    h = match_insert(toks(r + ['回答1']) if n == 1 else seq)
    h = min(h, len(seq))
    total += len(seq)
    computed += len(seq) - h
    print(f'请求 {n}: {"+".join(r)}，共 {len(seq)} 个 token，命中 {h}，要算 {len(seq) - h}')
print(f'\n五条请求的提示一共 {total} 个 token；有前缀缓存时预填充 {computed} 个，'
      f'占 {computed / total * 100:.1f}%')
print('\n树的样子：')
show()

# LRU：找最久没用的叶子
leaves = []
def walk(n):
    for c in n.kids.values():
        (leaves.append(c) if not c.kids else walk(c))
walk(root)
old = min(leaves, key=lambda x: x.last)
print(f'\n显存不够时，先淘汰最久没用的叶子：{segs(old.key)}（上次用在第 {old.last} 次访问）')
