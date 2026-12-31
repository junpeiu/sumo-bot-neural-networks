// the test panel on Drive (#/drive?tune=1): adjust how strong each key is, and drive alone
import { TUNE, NORMAL } from '../replay/drive';

const ROWS = [
  ['forward', 'W  forward', 40, 100],
  ['reverse', 'S  reverse', 40, 100],
  ['left', 'A  turn left', 40, 160],
  ['right', 'D  turn right', 40, 160],
  ['buildup', 'How fast keys build up', 20, 180],
] as const;
const KEY = 'sumo-tune';

export function tunePanel(
  viewer: HTMLElement,
  beside: HTMLElement,
  on: { alone(yes: boolean): void; done(): void },
) {
  try {
    Object.assign(TUNE, JSON.parse(localStorage.getItem(KEY) ?? '{}'));
  } catch {
    // a broken saved value: keep the normal strengths
  }
  const check = document.createElement('label');
  check.className = 'check';
  check.innerHTML = '<input type="checkbox"> Drive alone';
  beside.before(check);
  check.querySelector('input')!.addEventListener('change', (e) => {
    on.alone((e.target as HTMLInputElement).checked);
  });

  const box = document.createElement('details');
  box.className = 'tune';
  box.open = true;
  box.innerHTML = `<summary>Key strengths</summary>${ROWS.map(
    ([k, label, lo, hi]) =>
      `<label><span>${label}</span><output></output><input type="range" data-k="${k}" min="${lo}" max="${hi}" step="5"></label>`,
  ).join('')}<button type="button" class="btn">Back to normal</button>`;
  viewer.append(box);
  const inputs = [...box.querySelectorAll('input')];
  const show = () =>
    inputs.forEach((i) => {
      const v = Math.round(TUNE[i.dataset.k as keyof typeof TUNE] * 100);
      i.value = String(v);
      i.previousElementSibling!.textContent = `${v}%`;
    });
  const save = () => localStorage.setItem(KEY, JSON.stringify(TUNE));
  inputs.forEach((i) => {
    i.addEventListener('input', () => {
      TUNE[i.dataset.k as keyof typeof TUNE] = +i.value / 100;
      show();
      save();
    });
    i.addEventListener('change', () => on.done());
    i.addEventListener('pointerup', () => i.blur()); // give the keys back to the robot
  });
  box.querySelector('button')!.addEventListener('click', () => {
    Object.assign(TUNE, NORMAL);
    show();
    save();
    on.done();
  });
  show();
}
