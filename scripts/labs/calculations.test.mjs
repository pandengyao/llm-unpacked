import assert from 'node:assert/strict';
import { test } from 'node:test';
import { attention, kvCapacity, softmax } from '../../src/lib/labs/math.ts';
import { routeToken, runMoe } from '../../src/lib/labs/routing.ts';
import { schedule } from '../../src/lib/labs/scheduling.ts';
import { forwardToken, generation, prefill, sample, tokenize } from '../../src/lib/labs/toy.ts';

const close = (actual, expected) => assert.ok(Math.abs(actual - expected) < 1e-12, `${actual} ≠ ${expected}`);

test('Attention uses row softmax, scaled dot products and weighted V', () => {
  const q = [[2, 0], [0, 2]];
  const k = [[1, 0], [0, 1]];
  const v = [[4, -2], [0, 2]];
  const trace = attention(q, k, v, 2);
  assert.deepEqual(trace.scores, [[2, 0], [0, 2]]);
  assert.deepEqual(trace.scaled, [[1, 0], [0, 1]]);
  const high = 1 / (1 + Math.exp(-1));
  close(trace.weights[0][0], high);
  close(trace.weights[1][0], 1 - high);
  close(trace.output[0][0], 4 * high);
  close(trace.output[1][1], 4 * high - 2);
  const masked = attention(q, k, v, undefined, true);
  assert.equal(masked.scaled[0][1], -Infinity);
  assert.deepEqual(masked.weights[0], [1, 0]);
  assert.deepEqual(masked.output[0], [4, -2]);
  assert.deepEqual(attention(q, k, [[40, 0], [0, 22]], 2).weights, trace.weights);
});

test('Softmax preserves relative differences for large absolute logits', () => {
  const [a, b, c] = softmax([10001, 10000, -Infinity]);
  close(a, 0.7310585786300049);
  close(b, 0.2689414213699951);
  assert.equal(c, 0);
  close(a + b + c, 1);
  assert.throws(() => softmax([-Infinity]), RangeError);
});

test('KV payload is proportional to heads; block slack is per sequence', () => {
  // 2 B × K/V × 2 layers × 2 heads × d=4 -> 64 bytes/position.
  const strided = kvCapacity(3, 17, 2, 2, 4, 2, 8);
  assert.deepEqual(strided, { payload: 3264, reserved: 4608, slack: 1344, blocks: 9, tableBytes: 36 });
  assert.equal(kvCapacity(3, 17, 2, 4, 4, 2, 8).payload, 6528);
  assert.equal(kvCapacity(3, 17, 2, 1, 4, 2, 8).payload, 1632);
  assert.equal(kvCapacity(4, 128, 16, 1, 128, 2, 16).slack, 0);
});

test('Causal decode may reuse exact token prefixes and only appends processed inputs', () => {
  const ids = tokenize('我想读一本书').tokens.map(({ id }) => id);
  assert.deepEqual(ids, [2, 3, 4, 5, 6]);
  const prefix = prefill([2, 3, 4, 5, 7], 2).trace.cache;
  const cached = generation(ids, 2, prefix, 4);
  assert.equal(cached.hit, 4);
  assert.equal(prefill(ids, 2, prefill([9, 10, 11], 2).trace.cache).hit, 0);
  assert.equal(prefill(ids, 2, prefill(ids, 2).trace.cache).hit, 4);
  assert.deepEqual(cached.states.map(({ trace }) => trace.cache.length), [5, 6, 7, 8]);
  assert.equal(cached.states[0].trace.cache[0], prefix[0]);
  for (const { trace } of cached.states) {
    let history = [];
    for (const [position, { id }] of trace.cache.entries()) {
      const next = forwardToken(id, position, history, 2);
      history = next.cache;
      if (position === trace.cache.length - 1) assert.deepEqual(next.logits, trace.logits);
    }
    assert.deepEqual(trace.cache.map(({ k }) => k.map((head) => head.length)), trace.cache.map(() => [2, 2]));
  }
});

test('Teaching tokenizer preserves Unicode and the sampling draw follows cumulative probabilities', () => {
  assert.deepEqual(tokenize('🧪一本', 1), { tokens: [{ id: 1, text: '🧪' }], remaining: '一本' });
  assert.equal(tokenize('   ').tokens[0].id, 0);
  const logits = [999, 999, 0, 0, 0];
  const draw = sample(logits, 1, .51);
  assert.equal(draw.id, 3);
  assert.deepEqual(draw.intervals[3], { low: 1/3, high: 2/3 });
  assert.equal(sample(logits, 0, .99).id, 2);
  assert.deepEqual(sample(logits, 1, .99).probabilities, [0, 0, 1/3, 1/3, 1/3]);
});

test('MoE routes by biased scores, breaks ties by ID and normalizes only selected scores', () => {
  const trace = routeToken([1, 2], [[1, 0], [0, 1], [2, 0], [0, 0]], [0, 0, 0, 0], 2);
  assert.deepEqual(trace.scores, [1, 2, 2, 0]);
  assert.deepEqual(trace.routes, [{ expert: 1, weight: .5 }, { expert: 2, weight: .5 }]);
  const biased = routeToken([1, 2], [[1, 0], [0, 1], [2, 0]], [2, 0, 0], 2);
  assert.deepEqual(biased.routes.map(({ expert }) => expert), [0, 1]);
  close(biased.routes[0].weight, 0.7310585786300049);
  const result = runMoe(4, 2, 6, 3, 2);
  assert.equal(result.loads.reduce((sum, value) => sum + value, 0), 12);
  assert.equal(result.loads[0], 6);
  assert.equal(runMoe(4, 2, 6, 3, 1).remote, 0);
  for (const token of result.tokens) {
    close(token.assignments.reduce((sum, a) => sum + a.weight, 0), 1);
    token.output.forEach((v, d) => close(v, token.assignments.reduce((sum, a) => sum + a.weight * a.output[d], 0)));
  }
});

test('Hand-scheduled request trace yields TTFT, TPOT, P95, throughput and released KV', () => {
  const run = schedule([
    { id: 'A', arrival: 0, prompt: 2, generate: 2 },
    { id: 'B', arrival: 2000, prompt: 1, generate: 1 },
  ], 1, 2, 'continuous');
  assert.deepEqual(run.events.map(({ start, end }) => [start, end]), [[0, 840], [840, 2640], [2640, 3360]]);
  assert.deepEqual(run.requests.map(({ ttft, tpot, latency }) => [ttft, tpot, latency]), [[840, 1800, 2640], [1360, null, 1360]]);
  assert.deepEqual(run.events.map(({ peakBytes, residentBytes }) => [peakBytes, residentBytes]), [[65536, 65536], [98304, 0], [32768, 0]]);
  assert.equal(run.metrics.ttft, 1100);
  assert.equal(run.metrics.tpot, 1800);
  assert.equal(run.metrics.latency, 2000);
  assert.equal(run.metrics.p95, 2640);
  close(run.metrics.throughput, 3000000 / 3360);
});

test('Only continuous batching fills an early released slot and both policies respect arrivals', () => {
  const workloads = [{ id: 'A', arrival: 0, prompt: 1, generate: 3 },
    { id: 'B', arrival: 0, prompt: 1, generate: 1 }, { id: 'C', arrival: 0, prompt: 1, generate: 1 }];
  const fill = schedule(workloads, 2, 1, 'continuous');
  const wait = schedule(workloads, 2, 1, 'static');
  assert.equal(fill.requests[2].admitted, 840);
  assert.equal(fill.requests[2].completed, 2760);
  assert.equal(wait.requests[2].admitted, 4440);
  assert.equal(wait.requests[2].completed, 5160);
  const idle = schedule([{ id: 'A', arrival: 5000, prompt: 1, generate: 1 }], 1, 1, 'static');
  assert.deepEqual(idle.events.map(({ work }) => work.length), [0, 1]);
  assert.equal(idle.requests[0].ttft, 720);
  assert.throws(() => schedule(workloads, 0, 1, 'static'), RangeError);
});
