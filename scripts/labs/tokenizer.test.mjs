import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { buildTrace, label } from '../../src/components/widgets/tokenizer/trace.ts';

const data = JSON.parse(readFileSync(new URL('../../src/components/widgets/token-bpe.json', import.meta.url)));
for (const sample of data.samples) {
  test('Every frame preserves UTF-8 bytes and pre-tokenizer boundaries: ' + sample.text, () => {
    const { frames } = buildTrace(sample, data.merges, data.ids);
    const bytes = Buffer.from(sample.text);
    const boundaries = new Set();
    let offset = 0;
    for (const segment of sample.segments) {
      offset += Buffer.byteLength(segment);
      boundaries.add(offset);
    }
    assert.equal(frames[0].pieces.length, bytes.length);
    for (const [index, frame] of frames.entries()) {
      assert.equal(frame.pieces.map(p => p.hex).join(''), bytes.toString('hex'));
      for (const p of frame.pieces) {
        assert.equal(p.hex, bytes.subarray(p.start, p.end).toString('hex'));
        assert.ok(Number.isInteger(p.id));
      }
      const ends = new Set(frame.pieces.map(p => p.end));
      for (const boundary of boundaries) assert.ok(ends.has(boundary));
      if (index) {
        const previous = frames[index - 1];
        assert.ok(frame.rank > previous.rank);
        assert.equal(previous.pieces.length - frame.pieces.length, frame.joined.length);
        for (const { parents: [a, b] } of frame.joined) {
          assert.equal(a.end, b.start);
          assert.equal(a.segment, b.segment);
          assert.ok(previous.pieces.includes(a) && previous.pieces.includes(b));
        }
      }
    }
    assert.deepEqual(frames.at(-1).pieces.map(p => p.id), sample.expected);
  });
}
test('Full sentence uses 44 rules and includes a rule merging two occurrences', () => {
  const { frames } = buildTrace(data.samples[3], data.merges, data.ids);
  assert.equal(frames.length, 45);
  assert.ok(frames.some(frame => frame.joined.length === 2));
  assert.deepEqual([frames[0].pieces.length, frames.at(-1).pieces.length], [60, 14]);
});
test('Separate incomplete UTF-8 and space from rendered text', () => {
  assert.equal(label('e9be'), 'E9 BE');
  assert.equal(label('20'), '␣');
  assert.equal(label('e6a8a1e59e8b'), '模型');
});
test('A matching rule cannot bridge two pre-tokenizer segments', () => {
  const sample = { text: 'aa', segments: ['a', 'a'], expected: [64, 64] };
  const { frames } = buildTrace(sample, [['61', '61', 0]], { '61': 64, '6161': 256 });
  assert.equal(frames.length, 1);
  assert.deepEqual(frames[0].pieces.map(p => p.id), sample.expected);
});
