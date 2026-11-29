export const dot = (a: number[], b: number[]) => a.reduce((sum, value, i) => sum + value * b[i], 0);

export function softmax(values: number[]): number[] {
  const max = Math.max(...values);
  if (max === -Infinity) throw new RangeError('Softmax needs at least one unmasked value');
  const terms = values.map((x) => Math.exp(x - max));
  const total = terms.reduce((sum, x) => sum + x, 0);
  return terms.map((x) => x / total);
}

export function attention(q: number[][], k: number[][], v: number[][], scale = Math.sqrt(q[0].length), causal = false) {
  const scores = q.map((query) => k.map((key) => dot(query, key)));
  const scaled = scores.map((row, i) => row.map((value, j) => causal && j > i ? -Infinity : value / scale));
  const weights = scaled.map(softmax);
  const output = weights.map((row) => v[0].map((_, d) => dot(row, v.map((vector) => vector[d]))));
  return { scores, scaled, weights, output };
}

export function kvCapacity(batch: number, length: number, layers: number, kvHeads: number, headDim: number, bytes: number, blockSize: number) {
  const tokenBytes = 2 * layers * kvHeads * headDim * bytes;
  const blocks = batch * Math.ceil(length / blockSize);
  const payload = batch * length * tokenBytes;
  const reserved = blocks * blockSize * tokenBytes;
  return { payload, reserved, slack: reserved - payload, blocks, tableBytes: blocks * 4 };
}
