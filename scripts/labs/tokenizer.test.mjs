import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { splitRoutes } from '../../src/components/widgets/tokenizer/routes.ts';
import embedding from '../../src/components/widgets/tokenizer/embedding-rows.json' with { type: 'json' };
import { buildTrace, label, candidates, utf8Groups } from '../../src/components/widgets/tokenizer/trace.ts';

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
  const { frames } = buildTrace(data.samples.find(s => s.text.includes('token，再查表')), data.merges, data.ids);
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

test('Available rules include legal alternatives that lose and never merge', () => {
  const frames = buildTrace(data.samples.find(s => s.text === '模型'), data.merges, data.ids).frames;
  assert.deepEqual(candidates(frames[0].pieces, data.merges).map(c => c.rank),
    [23525, 44145, 98933, 99018]);
  for (const sample of data.samples) {
    const { frames } = buildTrace(sample, data.merges, data.ids);
    for (const [i, frame] of frames.entries()) {
      const options = candidates(frame.pieces, data.merges);
      assert.equal(options[0]?.rank, frames[i + 1]?.rank);
      assert.ok(options.every(c => c.left.segment === c.right.segment && c.left.end === c.right.start));
    }
  }
});

test('Concatenating UTF-8 payload groups reconstructs each scalar', () => {
  for (const c of ['a', ' ', 'é', '模', '龘', '𠀀']) {
    const groups = utf8Groups(c);
    assert.equal(parseInt(groups.map(g => g.payload).join(''), 2), c.codePointAt(0));
    assert.deepEqual(groups.map(g => parseInt(g.prefix + g.payload, 2)), [...Buffer.from(c)]);
    assert.ok(groups.slice(1).every(g => g.prefix === '10'));
  }
});

const expectedPhrases = {
  '模型': [['模型',104949]],
  '人工智能': [['人工智能',104455]],
  '大语言模型': [['大',26288],['语言',102064],['模型',104949]],
  '智能': [['智能',100168]],
  '模型模型': [['模型',104949],['模型',104949]],
};

test('Official IDs, byte-aligned boundaries and measured embedding rows for all common contexts', () => {
  const vocab = new Map(Object.entries(data.ids).map(([hex,id]) => [id,hex]));
  for (const [text, tokens] of Object.entries(expectedPhrases)) {
    const sample = data.samples.find(s => s.text === text);
    const routes = splitRoutes(sample, vocab);
    for (const row of routes) {
      assert.equal(row[0].start, 0);
      assert.equal(row.at(-1).end, Buffer.byteLength(text));
      row.slice(1).forEach((p,i) => assert.equal(row[i].end, p.start));
      assert.ok(row.every(p => Number.isInteger(p.id)));
    }
    assert.deepEqual(routes[3].map(p => [p.text,p.id]), tokens);
    for (const p of routes[3]) {
      assert.equal(Buffer.from(text).subarray(p.start,p.end).toString(), p.text);
      const vector = embedding.rows[p.id];
      assert.equal(vector.length, 8);
      assert.ok(vector.every(v => Number.isFinite(v) && Math.abs(v)<=.08));
    }
  }
});

test('The same suffix can move inside a larger token or retain its ID at a new position', () => {
  const vocab = new Map(Object.entries(data.ids).map(([hex,id]) => [id,hex]));
  const atSuffix = (text, suffix) => {
    const start = Buffer.byteLength(text.slice(0,-suffix.length));
    return splitRoutes(data.samples.find(s => s.text === text),vocab)[3].find(p => p.start <= start && p.end > start);
  };
  assert.deepEqual(atSuffix('智能','智能'), { text:'智能', id:100168, start:0, end:6 });
  assert.deepEqual(atSuffix('人工智能','智能'), { text:'人工智能', id:104455, start:0, end:12 });
  assert.deepEqual(atSuffix('大语言模型','模型'), { text:'模型', id:104949, start:9, end:15 });
  assert.deepEqual(atSuffix('模型模型','模型'), { text:'模型', id:104949, start:6, end:12 });
});
