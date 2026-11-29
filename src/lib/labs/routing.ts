import { dot, softmax } from './math.ts';

export function routeToken(input: number[], router: number[][], bias: number[], topK: number) {
  const scores = router.map((row, expert) => dot(row, input) + bias[expert]);
  const ids = scores.map((_, id) => id).sort((a, b) => scores[b] - scores[a] || a - b).slice(0, topK);
  const weights = softmax(ids.map((id) => scores[id]));
  return { scores, routes: ids.map((expert, index) => ({ expert, weight: weights[index] })) };
}

function expertForward(input: number[], expert: number) {
  const gain = 1 + expert / 8;
  const hidden = [
    Math.max(0, input[0] * gain + input[1] * .5),
    Math.max(0, input[0] * -.5 + input[1] * gain),
  ];
  const output = [hidden[0] - .25 * hidden[1], .5 * hidden[0] + hidden[1]];
  return { hidden, output };
}

export function runMoe(experts: number, topK: number, tokenCount: number, biasFirst: number, gpus: number) {
  const router = Array.from({ length: experts }, (_, id) => {
    const angle = id * 2 * Math.PI / experts;
    return [Math.cos(angle), Math.sin(angle)];
  });
  const bias = router.map((_, i) => i === 0 ? biasFirst : 0);
  const loads = router.map(() => 0);
  const traffic = Array.from({ length: gpus }, () => Array<number>(gpus).fill(0));
  const tokens = Array.from({ length: tokenCount }, (_, id) => {
    const owner = id % gpus;
    const angle = id * 2 * Math.PI / tokenCount + .25;
    const input = [Math.cos(angle), Math.sin(angle)];
    const { scores, routes } = routeToken(input, router, bias, topK);
    const assignments = routes.map(({ expert, weight }) => {
      const destination = expert % gpus;
      const { hidden, output } = expertForward(input, expert);
      loads[expert]++;
      if (owner !== destination) traffic[owner][destination]++;
      return { expert, weight, destination, hidden, output, contribution: output.map((value) => weight * value) };
    });
    const output = input.map((_, d) => assignments.reduce((sum, { contribution }) => sum + contribution[d], 0));
    return { input, owner, scores, assignments, output };
  });
  return { router, bias, tokens, loads, traffic, remote: traffic.flat().reduce((sum, count) => sum + count, 0) };
}
