import { label, type Sample } from './trace.ts';

export interface TokenSpan { id: number; text: string; start: number; end: number }
type Entry = [text: string, id: number, length: number];

function spans(entries: Entry[]): TokenSpan[] {
  let offset = 0;
  return entries.map(([text, id, length]) => {
    const start = offset;
    offset += length;
    return { text, id, start, end: offset };
  });
}

const encoder = new TextEncoder();
// All examples share this teaching dictionary and use row 0 for unknown items.
const words = new Map([['人工', 1], ['智能', 2], ['语言', 3], ['模型', 4]]);

export function splitRoutes(sample: Sample, vocab: Map<number, string>) {
  const bytes = encoder.encode(sample.text);
  return [
    spans(Array.from(bytes, byte => [byte.toString(16).padStart(2,'0').toUpperCase(), byte, 1])),
    spans(Array.from(sample.text, c => [c, c.codePointAt(0)!, encoder.encode(c).length])),
    spans(Array.from(sample.text.matchAll(/人工|智能|语言|模型|./gu), ([word]) =>
      [words.has(word) ? word : '未知', words.get(word) ?? 0, encoder.encode(word).length])),
    spans(sample.expected.map(id => {
      const hex = vocab.get(id)!;
      return [label(hex), id, hex.length / 2];
    })),
  ];
}
