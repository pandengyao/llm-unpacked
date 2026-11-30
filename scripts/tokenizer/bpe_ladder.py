"""Export the Tokenizer page fixtures from Qwen/Qwen3-0.6B's tokenizer.json.

Run with python3 bpe_ladder.py /path/to/tokenizer.json (requires tokenizers).
Store only the pairs and vocabulary entries needed to replay these examples.
"""
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer
import json
import sys

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parents[1] / "src/components/widgets/token-bpe.json"
EXAMPLES = ["模型", "人工智能", "大语言模型", "智能", "模型模型",
            "龘", "𠀀", "大语言模型把文字切成 token，再查表变成向量", "token", " token"]


def byte_alphabet():
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    missing = sorted(set(range(256)) - set(visible))
    return {chr(code): byte for byte, code in
            zip(visible + missing, visible + list(range(256, 256 + len(missing))))}


def export(path):
    tokenizer = Tokenizer.from_file(str(path))
    model = json.loads(path.read_text())["model"]
    ranks = {tuple(pair): rank for rank, pair in enumerate(model["merges"])}
    alphabet = byte_alphabet()
    used = {}
    ids = {}
    samples = []

    def hexify(piece):
        return bytes(alphabet[c] for c in piece).hex()

    for text in EXAMPLES:
        final_ids = []
        segments = []
        for encoded, (start, end) in tokenizer.pre_tokenizer.pre_tokenize_str(text):
            segment = text[start:end]
            assert bytes.fromhex(hexify(encoded)) == segment.encode("utf-8")
            segments.append(segment)
            pieces = list(encoded)
            for piece in pieces:
                ids[hexify(piece)] = model["vocab"][piece]
            while len(pieces) > 1:
                candidates = [(ranks[p], i, p) for i, p in enumerate(zip(pieces, pieces[1:])) if p in ranks]
                if not candidates:
                    break
                # Keep losing legal pairs too, so the displayed choice is exhaustive.
                for order, _, (a, b) in candidates:
                    used[order] = [hexify(a), hexify(b), order]
                _, index, (left, right) = min(candidates)
                joined = left + right
                ids[hexify(joined)] = model["vocab"][joined]
                pieces[index:index + 2] = [joined]
            final_ids.extend(model["vocab"][piece] for piece in pieces)
        assert final_ids == tokenizer.encode(text, add_special_tokens=False).ids
        samples.append(dict(text=text, segments=segments, expected=final_ids))
    return dict(samples=samples, nMerges=len(ranks), ids=ids, merges=[used[k] for k in sorted(used)])


if __name__ == "__main__":
    data = export(Path(sys.argv[1]))
    OUTPUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f'{len(data["samples"])} examples match the reference tokenizer')
    reference = Tokenizer.from_file(sys.argv[1])
    corpus = (HERE / "corpus-zh.txt").read_text()
    print(f'{len(corpus)} 汉字 → {len(reference.encode(corpus, add_special_tokens=False).ids)} token')
    for name, start, end in [("GB2312 一级", 0xB0, 0xD8), ("GB2312 二级", 0xD8, 0xF8)]:
        chars = [bytes((a, b)).decode("gb2312", errors="ignore")
                 for a in range(start, end) for b in range(0xA1, 0xFF)]
        counts = Counter(len(encoding.ids) for encoding in reference.encode_batch(
            [char for char in chars if char], add_special_tokens=False))
        print(name, dict(counts))
