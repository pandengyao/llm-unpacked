import { kvCapacity } from './math.ts';

export interface RequestInput {
  id: string;
  arrival: number; // microseconds
  prompt: number;
  generate: number;
}
type Policy = 'static' | 'continuous';
type Phase = 'prefill' | 'decode';
interface Work { id: string; phase: Phase; inputTokens: number }
interface Runtime { request: RequestInput; prefilled: number; emitted: number[]; admitted: number | null; completed: number | null }
interface Snapshot {
  id: string;
  status: 'future' | 'queued' | 'prefill' | 'decode' | 'done';
  prefilled: number;
  emitted: number;
  retained: number;
}

export interface BatchEvent {
  start: number;
  end: number;
  work: Work[];
  state: Snapshot[];
  peakBytes: number;
  residentBytes: number;
}

const kvPositions = ({ prefilled, emitted }: Runtime) => prefilled + Math.max(0, emitted.length - 1);
const payload = (positions: number) => kvCapacity(1, positions, 16, 4, 128, 2, 1).payload;
const mean = (values: number[]) => values.length ? values.reduce((sum, n) => sum + n, 0) / values.length : null;

export function schedule(inputs: RequestInput[], slots: number, promptChunk: number, policy: Policy) {
  const positive = (value: number) => Number.isSafeInteger(value) && value > 0;
  if (!inputs.length || !positive(slots) || !positive(promptChunk) ||
    inputs.some(({ arrival, prompt, generate }) => !Number.isSafeInteger(arrival) || arrival < 0 || !positive(prompt) || !positive(generate))) {
    throw new RangeError('Scheduling needs positive integer lengths and slots and non-negative integer arrivals');
  }
  const records: Runtime[] = inputs.map((request) => ({ request, prefilled: 0, emitted: [], admitted: null, completed: null }));
  const pending = [...records].sort((a, b) => a.request.arrival - b.request.arrival);
  let active: Runtime[] = [];
  const events: BatchEvent[] = [];
  let now = 0;
  while (pending.length || active.length) {
    const start = now;
    if (policy === 'continuous' || active.length === 0) {
      while (active.length < slots && pending[0] && pending[0].request.arrival <= start) {
        const request = pending.shift()!;
        request.admitted = start;
        active.push(request);
      }
    }
    const work: Work[] = active.map((record) => record.prefilled < record.request.prompt
      ? { id: record.request.id, phase: 'prefill', inputTokens: Math.min(promptChunk, record.request.prompt - record.prefilled) }
      : { id: record.request.id, phase: 'decode', inputTokens: 1 });
    if (!work.length) {
      now = pending[0].request.arrival;
    } else {
      const prompt = work.reduce((sum, task) => sum + (task.phase === 'prefill' ? task.inputTokens : 0), 0);
      const decode = work.filter((task) => task.phase === 'decode').length;
      now += 600 + 120 * prompt + (decode ? 1200 + 300 * (decode - 1) : 0);
      for (const [i, record] of active.entries()) {
        const task = work[i];
        if (task.phase === 'prefill') record.prefilled += task.inputTokens;
        // Last prefill emits the first token. A decode execution consumes the preceding output.
        if (record.prefilled === record.request.prompt) record.emitted.push(now);
        if (record.emitted.length === record.request.generate) record.completed = now;
      }
    }
    const peakTokens = active.reduce((sum, record) => sum + kvPositions(record), 0);
    active = active.filter((record) => record.completed === null);
    const state: Snapshot[] = records.map((record) => {
      const { completed, admitted, request, emitted, prefilled } = record;
      const status = completed !== null ? 'done' : request.arrival > now ? 'future' : admitted === null ? 'queued'
        : prefilled < request.prompt ? 'prefill' : 'decode';
      return { id: request.id, status, prefilled, emitted: emitted.length, retained: completed === null ? kvPositions(record) : 0 };
    });
    events.push({ start, end: now, work, state, peakBytes: payload(peakTokens), residentBytes: payload(state.reduce((sum, record) => sum + record.retained, 0)) });
  }

  const requests = records.map(({ request, admitted, completed, emitted }) => ({
    ...request, admitted: admitted!, completed: completed!, ttft: emitted[0] - request.arrival,
    tpot: emitted.length > 1 ? (emitted.at(-1)! - emitted[0]) / (emitted.length - 1) : null,
    latency: completed! - request.arrival, emitted,
  }));
  const latencies = requests.map(({ latency }) => latency).sort((a, b) => a - b);
  const wall = now - Math.min(...inputs.map(({ arrival }) => arrival));
  const metrics = {
    ttft: mean(requests.map(({ ttft }) => ttft))!,
    tpot: mean(requests.flatMap(({ tpot }) => tpot === null ? [] : [tpot])),
    latency: mean(latencies)!,
    p95: latencies[Math.ceil(.95 * latencies.length) - 1],
    throughput: requests.reduce((sum, { generate }) => sum + generate, 0) * 1e6 / wall,
    peakBytes: Math.max(...events.map(({ peakBytes }) => peakBytes)),
    end: now,
  };
  return { events, requests, metrics };
}
