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
const characterIds: Record<string, number> = { 模: 0, 型: 1, 龘: 2 };

export function splitRoutes(sample: Sample, vocab: Map<number, string>) {
  const bytes = encoder.encode(sample.text);
  return [
    spans(Array.from(bytes, byte => [byte.toString(16).padStart(2,'0').toUpperCase(), byte, 1])),
    spans(Array.from(sample.text, c => [c, characterIds[c], encoder.encode(c).length])),
    spans(Array.from(sample.text.matchAll(/模型|./gu), ([word]) =>
      [word === '模型' ? word : '未知', word === '模型' ? 1 : 0, encoder.encode(word).length])),
    spans(sample.expected.map(id => {
      const hex = vocab.get(id)!;
      return [label(hex), id, hex.length / 2];
    })),
  ];
}
