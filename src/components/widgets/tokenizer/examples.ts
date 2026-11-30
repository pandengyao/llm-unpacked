import { writable } from 'svelte/store';
import data from '../token-bpe.json';
import { splitRoutes } from './routes';

export const commonPhrases = ['模型', '人工智能', '大语言模型'] as const;
export const longSentence = '大语言模型把文字切成 token，再查表变成向量';
export const contextPairs = [
  { focus: '智能', texts: ['智能', '人工智能'] },
  { focus: '模型', texts: ['模型', '大语言模型', '模型模型'] },
];
const vocab = new Map(Object.entries(data.ids).map(([hex,id]) => [id,hex]));

export function sampleFor(text: string) {
  const sample = data.samples.find(s => s.text === text);
  if (!sample) throw new Error('Missing tokenizer sample: ' + text);
  return sample;
}

// Keep a token's color across phrase comparisons, including repeated occurrences.
const comparedIds = new Set(contextPairs.flatMap(pair => pair.texts.flatMap(t => sampleFor(t).expected)));
const colors = new Map([...comparedIds].map((id,i) => [id, 'var(--c-obj-'+(i%4+1)+')']));
export function tokenColor(id: number) { return colors.get(id) ?? 'var(--fig-soft)'; }

export function routesFor(text: string) {
  return splitRoutes(sampleFor(text), vocab);
}

// Shared by the merge tree and the lookup figure. Offset is always in UTF-8 bytes.
export const selection = writable({ text: '模型', offset: 0, method: 3 });
export function selectPhrase(text: string, offset = 0) {
  selection.set({ text, offset, method: 3 });
}
