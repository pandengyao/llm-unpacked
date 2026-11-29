import { attention, dot, softmax } from './math.ts';

export const vocab = ['〈起始〉', '〈未知〉', '我', '想', '读', '一本', '书', '小说', '。', '今天', '学习', '模型'] as const;
export const HIDDEN = 8;
export const QUERY_HEADS = 4;
export const HEAD_DIM = 2;
const pieces = vocab.slice(2).map((text, i) => ({ text, id: i + 2 })).sort((a, b) => b.text.length - a.text.length);

export function tokenize(prompt: string, limit = 8) {
  let remaining = prompt.trimStart();
  const tokens: { text: string; id: number }[] = [];
  while (remaining && tokens.length < limit) {
    const match = pieces.find(({ text }) => remaining.startsWith(text));
    const char = String.fromCodePoint(remaining.codePointAt(0)!);
    const token = match ?? { text: char, id: 1 };
    tokens.push(token);
    remaining = remaining.slice(token.text.length).trimStart();
  }
  if (!tokens.length) tokens.push({ text: vocab[0], id: 0 });
  return { tokens, remaining };
}

const matrix = (rows: number, width: number, seed: number) =>
  Array.from({ length: rows }, (_, i) => Array.from({ length: width }, (_, j) =>
    Math.round(4 * Math.sin((i + 1) * (j + 2) + seed)) / 8));
const embedding = matrix(vocab.length, HIDDEN, 1);
const wq = matrix(HIDDEN, HIDDEN, 2);
const wk = matrix(HIDDEN, HIDDEN, 3);
const wv = matrix(HIDDEN, HIDDEN, 4);
const wo = matrix(HIDDEN, HIDDEN, 5);
const up = matrix(12, HIDDEN, 6);
const down = matrix(HIDDEN, 12, 7);
const linear = (weights: number[][], input: number[]) => weights.map((row) => dot(row, input));
const add = (a: number[], b: number[]) => a.map((value, i) => value + b[i]);
const rmsNorm = (x: number[]) => {
  const scale = Math.sqrt(dot(x, x) / x.length + 1e-6);
  return x.map((value) => value / scale);
};
const heads = (x: number[], count: number) => Array.from({ length: count }, (_, i) => x.slice(i * HEAD_DIM, (i + 1) * HEAD_DIM));

export interface CacheRow { id: number; k: number[][]; v: number[][] }

export function forwardToken(id: number, position: number, cache: CacheRow[], groups: number) {
  const embed = embedding[id];
  const positions = embed.map((_, i) => 0.12 * Math.sin((position + 1) / (i + 1)));
  const input = add(embed, positions);
  const normalized = rmsNorm(input);
  const q = heads(linear(wq, normalized), QUERY_HEADS);
  const row = { id, k: heads(linear(wk.slice(0, groups * HEAD_DIM), normalized), groups), v: heads(linear(wv.slice(0, groups * HEAD_DIM), normalized), groups) };
  const nextCache = [...cache, row];
  const read = q.map((query, h) => {
    const group = Math.floor(h / (QUERY_HEADS / groups));
    return attention([query], nextCache.map((cell) => cell.k[group]), nextCache.map((cell) => cell.v[group]));
  });
  const context = read.flatMap((head) => head.output[0]);
  const residual = add(input, linear(wo, context));
  const activated = linear(up, rmsNorm(residual)).map((value) => Math.max(0, value));
  const output = add(residual, linear(down, activated));
  const logits = linear(embedding, rmsNorm(output));
  return { embed, positions, input, normalized, q, row, cache: nextCache, read, context, residual, activated, output, logits };
}

export function prefill(ids: number[], groups = QUERY_HEADS, prefix: CacheRow[] = []) {
  // Only K/V are cached. Keep the final query so its output and logits can be computed.
  let hit = 0;
  while (hit < prefix.length && hit < ids.length - 1 && prefix[hit].id === ids[hit]) hit++;
  let cache = prefix.slice(0, hit);
  let trace = forwardToken(ids[hit], hit, cache, groups);
  cache = trace.cache;
  for (let i = hit + 1; i < ids.length; i++) {
    trace = forwardToken(ids[i], i, cache, groups);
    cache = trace.cache;
  }
  return { hit, trace };
}

export function sample(logits: number[], temperature: number, draw: number) {
  const allowed = logits.slice(2);
  const top = allowed.indexOf(Math.max(...allowed));
  const distribution = temperature === 0
    ? allowed.map((_, i) => Number(top === i))
    : softmax(allowed.map((value) => (value - allowed[top]) / temperature));
  const probabilities = [0, 0, ...distribution];
  let cumulative = 0;
  const intervals = probabilities.map((probability) => {
    const low = cumulative;
    cumulative += probability;
    return { low, high: cumulative };
  });
  const id = probabilities.findIndex((p, index) => p > 0 && intervals[index].high > draw);
  return { id: id < 0 ? probabilities.findLastIndex((p) => p > 0) : id, probabilities, intervals };
}

export function generation(ids: number[], groups: number, prefix: CacheRow[], tokens: number) {
  const { trace, hit } = prefill(ids, groups, prefix);
  const states = [{ trace, next: sample(trace.logits, 0, 0).id }];
  for (let i = 1; i < tokens; i++) {
    const last = states[i - 1];
    const current = forwardToken(last.next, last.trace.cache.length, last.trace.cache, groups);
    states.push({ trace: current, next: sample(current.logits, 0, 0).id });
  }
  return { hit, states };
}
