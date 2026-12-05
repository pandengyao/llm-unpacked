"""Regenerate the published byte-BPE comparison with OpenAI's public tiktoken tables.

Run with tiktoken installed: python3 scripts/tokenizer/evolution_data.py
"""
import json
from pathlib import Path

import regex
import tiktoken


def token_bytes(encoding, text):
    ids = encoding.encode_ordinary(text)
    tokens = [
        {"id": token, "hex": encoding.decode_single_token_bytes(token).hex()}
        for token in ids
    ]
    assert bytes.fromhex("".join(token["hex"] for token in tokens)) == text.encode()
    return tokens


def main():
    inputs = ("世界", "人工智能", "🙂", "龘")
    names = ("gpt2", "cl100k_base", "o200k_base")
    encodings = [tiktoken.get_encoding(name) for name in names]
    mixed = "Hello, 世界! 👋"
    gpt2 = encodings[0]
    chunks = [
        {"text": text, "tokens": token_bytes(gpt2, text)}
        for text in regex.findall(gpt2._pat_str, mixed)
    ]
    assert [token for chunk in chunks for token in chunk["tokens"]] == token_bytes(gpt2, mixed)
    data = {
        "encodings": names,
        "gpt2Pretoken": {"input": mixed, "chunks": chunks},
        "examples": {
            text: [token_bytes(encoding, text) for encoding in encodings]
            for text in inputs
        },
    }
    output = Path(__file__).resolve().parents[2] / "src/data/tokenizer-evolution.json"
    output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
