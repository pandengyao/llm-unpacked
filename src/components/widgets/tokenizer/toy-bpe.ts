// A toy character corpus with a–z already in its starting alphabet.
export const corpus = [
  { text: 'low', frequency: 5 },
  { text: 'lower', frequency: 2 },
  { text: 'new', frequency: 6 },
];
export const example = 'lowest';
interface Pair { left: string; right: string; count: number }
interface Frame {
  rows: string[][];
  encoding: string[];
  total: number;
  rule: Pair | null;
}

function merge(symbols: string[], { left, right }: Pair) {
  const result = [];
  for (let i = 0; i < symbols.length; i++) {
    if (symbols[i] === left && symbols[i + 1] === right) {
      result.push(left + right);
      i++;
    } else result.push(symbols[i]);
  }
  return result;
}

export const frames: Frame[] = [{
  rows: corpus.map(({text}) => Array.from(text)),
  encoding: Array.from(example),
  total: corpus.reduce((sum, {text, frequency}) => sum + text.length * frequency, 0),
  rule: null,
}];

for (let step = 0; step < 4; step++) {
  const before = frames[step];
  const pairs = new Map<string, Pair>();
  before.rows.forEach((symbols, row) => {
    for (let i = 1; i < symbols.length; i++) {
      const left = symbols[i - 1], right = symbols[i];
      const key = left + '|' + right;
      const pair = pairs.get(key) ?? { left, right, count: 0 };
      pair.count += corpus[row].frequency;
      pairs.set(key, pair);
    }
  });
  // Stable sort resolves ties by the first occurrence in the corpus order.
  const rule = [...pairs.values()].sort((a,b) => b.count - a.count)[0];
  const rows = before.rows.map(row => merge(row, rule));
  frames.push({
    rows,
    encoding: merge(before.encoding, rule),
    total: rows.reduce((sum, row, i) => sum + row.length * corpus[i].frequency, 0),
    rule,
  });
}
