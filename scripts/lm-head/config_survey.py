# 从各模型的 config.json 里读出和输出层、MTP 有关的字段：
# vocab_size、hidden_size、tie_word_embeddings、num_nextn_predict_layers（以及其他名字的 MTP 字段）。
# 用法：python3 -I config_survey.py <放 config.json 的目录>
# 目录里的文件名是 {org}_{repo}.json（和 scripts/fetch_layer_patterns.py 的 HFCFG_DIR 一样）。
# 没有这个目录时，先用 curl 从 https://huggingface.co/<repo>/resolve/main/config.json 下载。
import json
import pathlib
import sys

d = pathlib.Path(sys.argv[1])
MTP_KEYS = ('num_nextn_predict_layers', 'mtp_num_layers', 'num_mtp_layers', 'mtp_config', 'n_mtp_layers',
            'nextn_predict_layers', 'mtp_layers_block_type', 'num_mtp_modules', 'mtp_num_hidden_layers')


def find(c, key):
    # 先看顶层，再看 text_config / llm_config 一类的子配置
    if key in c:
        return c[key]
    for sub in ('text_config', 'llm_config', 'language_config', 'model_config'):
        if isinstance(c.get(sub), dict) and key in c[sub]:
            return c[sub][key]
    return None


print(f"{'repo':52s} {'vocab':>8s} {'hidden':>6s} {'tie':>6s}  表参数(M)  mtp")
for f in sorted(d.glob('*.json')):
    c = json.loads(f.read_text(encoding='utf-8'))
    v, h = find(c, 'vocab_size'), find(c, 'hidden_size') or find(c, 'dim') or find(c, 'd_model')
    tie = find(c, 'tie_word_embeddings')
    mtp = {k: find(c, k) for k in MTP_KEYS if find(c, k) is not None}
    table = v * h / 1e6 if isinstance(v, int) and isinstance(h, int) else float('nan')
    print(f'{f.stem:52s} {str(v):>8s} {str(h):>6s} {str(tie):>6s}  {table:9.1f}  {json.dumps(mtp, ensure_ascii=False)[:160]}')
