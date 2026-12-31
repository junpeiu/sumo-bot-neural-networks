// picks an opening from what it has seen, never from who the opponent is
type Layer = { weights: number[][]; biases: number[] };
export type OpeningSelector = {
  format: 'sumo-opening-selector-v1';
  delay: number;
  layers: Layer[];
  alternative: { layers: Layer[] };
};
export function openingRunner(
  value: OpeningSelector,
  alternative: (raw: readonly number[]) => number[],
) {
  if (
    value.format !== 'sumo-opening-selector-v1' ||
    !Number.isFinite(value.delay) ||
    value.delay < 0.05 ||
    value.delay > 10
  )
    throw Error('Invalid opening selector');
  if (!Array.isArray(value.layers) || value.layers.length !== 2)
    throw Error('Invalid opening selector layers');
  let width = 36;
  value.layers.forEach((l, i) => {
    const n = i === 0 ? 24 : 2;
    if (
      l.weights?.length !== n ||
      l.biases?.length !== n ||
      !l.biases.every(Number.isFinite) ||
      l.weights.some((r) => r.length !== width || !r.every(Number.isFinite))
    )
      throw Error('Invalid opening selector weights');
    width = n;
  });
  let previous: number | null = null,
    choice = -1;
  return (raw: readonly number[], features: number[], ordinary: number[]): number[] => {
    const now = Math.fround(Math.fround(1 - Math.fround(raw[14])) * 45);
    if (previous === null || now < previous - 1e-6) choice = -1;
    previous = now;
    if (choice < 0 && now >= value.delay) {
      let x = features;
      value.layers.forEach((layer, index) => {
        x = layer.weights.map((w, i) => {
          const y = w.reduce((sum, v, k) => sum + v * x[k], layer.biases[i]);
          return index === 0 ? Math.tanh(y) : y;
        });
      });
      choice = x[1] > x[0] ? 1 : 0;
    }
    return choice === 1 ? alternative(raw) : ordinary;
  };
}
