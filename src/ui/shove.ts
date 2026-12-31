// the record of everyone who has driven against a robot, as a pen drawing of a shoving match: the
// bar is all the matches so far, and the two robots stand where the points are split. a new match
// brings the drawing to life: whoever won it gets under the other, lifts it and drives it back
import type { Record3 } from '../backend';
import { reduced } from './shared';
import { inkHit, inkPlace, inkPlusOne, inkRobot, inkTiles, SIZE, WHEEL } from './shove-ink';
import '../styles/shove.css';

const WORDS = ['won', 'drawn', 'lost'];
export const matchesIn = (r: Record3) => r[0] + r[1] + r[2];
// the visitors' share of the points, 0 to 100. a draw is half a point each
export const peopleShare = (r: Record3) => (100 * (r[0] + r[1] / 2)) / Math.max(1, matchesIn(r));
// two shares as text, with a second decimal when it takes one to tell them apart
export function shares(from: number, to: number): [string, string] {
  const d = from !== to && from.toFixed(1) === to.toFixed(1) ? 2 : 1;
  return [from, to].map((v) => `${v % 100 ? v.toFixed(d) : v}%`) as [string, string]; // 0% and 100% as they are
}
const count = (n: number) => n.toLocaleString('en-US');

type Step = [ms: number, transform: string, ease?: string];
const OUT = 'cubic-bezier(.16,1,.3,1)',
  SOFT = 'cubic-bezier(.4,0,.2,1)',
  FALL = 'cubic-bezier(.6,0,1,.7)';
// when things happen in the shove, in ms
const HIT = 560,
  DROP = 1640,
  END = 2700;
// moves an element through a list of moments, each eased towards the next
function act(el: Element, steps: Step[], total = END) {
  return el.animate(
    steps.map(([ms, transform, easing = SOFT]) => ({ offset: ms / total, transform, easing })),
    { duration: total },
  );
}
let tiles: string[] | null = null;

export class Shove {
  el = document.createElement('div');
  private seen: IntersectionObserver | null = null;

  constructor() {
    this.el.className = 'shove';
    this.el.innerHTML = `<div class="shove-ring" role="img">${inkPlace()}<span class="shove-bar"><i></i><i></i><i></i></span><span class="shove-them">${inkRobot(-1)}</span><span class="shove-you">${inkRobot(1)}</span></div>
      <p class="shove-n" aria-hidden="true">${WORDS.map((w) => `<span><b>0</b> ${w}</span>`).join('')}</p>`;
    tiles ??= inkTiles();
    tiles.forEach((t, i) => this.el.style.setProperty(`--ink-${i}`, t));
    // it inks itself in the first time it is seen
    if (reduced()) return;
    this.el.classList.add('blank');
    this.seen = new IntersectionObserver(
      ([e]) => {
        if (!e.isIntersecting) return;
        this.seen!.disconnect();
        this.el.classList.replace('blank', 'inking');
      },
      { threshold: 0.35 },
    );
    this.seen.observe(this.el);
  }
  private $ = <E extends Element>(s: string) => this.el.querySelector(s) as E;

  rival(name: string, color: string) {
    this.el.style.setProperty('--bot', color);
    this.el.dataset.name = name;
  }
  // stand at this record. the bar and the robots slide there
  show(rec: Record3) {
    const n = matchesIn(rec);
    this.el.classList.toggle('none', !n);
    this.el.style.setProperty('--at', `${n ? peopleShare(rec) : 50}%`);
    this.el.querySelectorAll<HTMLElement>('.shove-bar i').forEach((x, i) => {
      x.style.flexGrow = String(n ? rec[i] / n : 0);
      x.classList.toggle('zero', !rec[i]);
    });
    this.el.querySelectorAll('.shove-n b').forEach((x, i) => (x.textContent = count(rec[i])));
    this.$('.shove-ring').setAttribute(
      'aria-label',
      n
        ? `Everyone against ${this.el.dataset.name}: ${rec.map((x, i) => `${count(x)} ${WORDS[i]}`).join(', ')}.`
        : `Nobody has driven against ${this.el.dataset.name} yet.`,
    );
  }
  // one more match
  add(rec: Record3, which: 0 | 1 | 2) {
    const ended = ['won', 'drew', 'lost'][which];
    if (reduced()) {
      this.el.classList.add(ended);
      return this.show(rec);
    }
    this.seen?.disconnect();
    this.el.classList.remove('blank', 'inking');
    this.el.classList.add('alive');
    const ring = this.$<HTMLElement>('.shove-ring'),
      unit = this.$<HTMLElement>('.shove-you').offsetWidth / SIZE; // pixels in a drawing unit
    for (const side of [0, 1] as const) this.fight(side, which, unit);
    const jolt = (px: number) =>
      ring.animate(
        { transform: ['none', `translateY(${px}px)`, `translateY(${-px * 0.6}px)`, 'none'] },
        180,
      );

    setTimeout(() => {
      const spot = document.createElement('span'); // stays where they met
      spot.className = 'shove-spot';
      spot.style.left = this.el.style.getPropertyValue('--at');
      spot.innerHTML = inkHit();
      ring.append(spot);
      this.scatter(spot, which);
      jolt(2.5);
      this.show(rec);
      const n = this.el.querySelectorAll<HTMLElement>('.shove-n span')[which];
      n.classList.add('new');
      n.insertAdjacentHTML('beforeend', inkPlusOne());
    }, HIT);
    setTimeout(() => jolt(1.5), DROP);
    setTimeout(() => {
      this.el.classList.add(ended);
      this.el.classList.remove('alive');
    }, END);
  }
  // how one robot moves. side 0 is the visitor, on the left
  private fight(side: 0 | 1, which: 0 | 1 | 2, unit: number) {
    const box = this.$<HTMLElement>(side ? '.shove-them' : '.shove-you'),
      on = (part: string) => box.querySelector(part)!,
      face = side ? -1 : 1, // the way it faces
      won = which === side * 2,
      drew = which === 1,
      drive = drew ? 0 : which ? -46 : 46, // how far the winner drives the other
      x = (v: number) => `translateX(${(v * unit).toFixed(1)}px)`,
      // nose up is positive, whichever way it faces. the wheels leave the ground a little
      lean = (deg: number) => `translateY(${-Math.max(0, deg) * 0.4}px) rotate(${-face * deg}deg)`;
    const under = face * 31; // the ploughs overlap while one is lifted
    box.style.zIndex = won ? '2' : '1';
    // back off, charge, meet, push, roll to the new place
    act(box, [
      [0, x(0)],
      [350, x(-face * 62), 'cubic-bezier(.75,0,1,.55)'],
      [HIT, x(0), OUT],
      ...(drew
        ? ([
            [760, x(under * 0.3)],
            [DROP - 90, x(under * 0.25), FALL],
            [DROP, x(-face * 7), OUT],
          ] as Step[])
        : ([
            [820, x(drive * 0.45 + (won ? under : 0)), 'linear'],
            [DROP - 90, x(drive + (won ? under : 0))],
            [DROP + 60, x(drive + (won ? -face * 4 : 0)), 'linear'],
            [DROP + 180, x(drive), SOFT],
          ] as Step[])),
      [END, x(0)],
    ]);
    const up = drew ? 11 : 15;
    act(on('.tilt'), [
      [0, lean(0)],
      [120, lean(-1.5)],
      [350, lean(2.5), 'linear'],
      [HIT, lean(0), OUT],
      ...(won
        ? ([
            [640, lean(-2)],
            [900, lean(1)],
            [DROP, lean(1.5)],
            [DROP + 160, lean(0)],
          ] as Step[])
        : ([
            [760, lean(up)],
            [960, lean(up - 4)],
            [1160, lean(up + 1)],
            [1360, lean(up - 3)],
            [DROP - 110, lean(up), FALL],
            [DROP, lean(-1.5), OUT],
            [DROP + 90, lean(3), FALL],
            [DROP + 190, lean(0)],
          ] as Step[])),
      [END, lean(0)],
    ]);
    // the wheel turns with the ground, and slips while they push. it ends as it started
    const turn = (v: number) => `rotate(${((v / WHEEL.r) * 180) / Math.PI}deg)`,
      slip = `rotate(${face * (won ? 720 : 1080)}deg)`;
    act(on('.wheel'), [
      [0, turn(0)],
      [350, turn(-face * 62), 'cubic-bezier(.75,0,1,.55)'],
      [HIT, turn(0), 'linear'],
      [DROP, slip, OUT],
      [END, slip],
    ]);
    // the aerial whips, and again when the robot lands
    const whip = (from: number, by: number): Step[] =>
      [1, -0.75, 0.5, -0.3, 0.14, 0].map((k, i) => [
        from + 60 + i * 105,
        `rotate(${face * by * k}deg)`,
      ]);
    act(on('.aerial'), [
      [0, 'rotate(0deg)'],
      [350, `rotate(${face * 5}deg)`],
      [HIT - 30, `rotate(${-face * 9}deg)`],
      ...whip(HIT, won ? 15 : 24),
      ...(won ? [] : whip(DROP, 17)),
      [END, 'rotate(0deg)'],
    ]);
  }
  // the burst where they met, the drops and loose parts it throws, and the dust behind the wheels
  private scatter(spot: HTMLElement, which: 0 | 1 | 2) {
    const all = (s: string) => [...spot.querySelectorAll(s)];
    all('.burst path').forEach((x, i) =>
      x.animate(
        [
          { strokeDashoffset: 1.2, easing: OUT },
          { strokeDashoffset: 0, offset: 0.35, easing: FALL },
          { strokeDashoffset: -1.2 },
        ],
        { duration: 460, delay: i * 9, fill: 'both' },
      ),
    );
    // it goes with the push
    spot
      .querySelector('.burst')!
      .animate(
        { transform: ['none', `translateX(${[24, 0, -24][which]}px)`] },
        { duration: 460, easing: OUT, fill: 'both' },
      );
    const from = which === 1 ? [0, 1, 2, 3, 4, 5] : which === 0 ? [0, 1, 2] : [3, 4, 5];
    all('.puffs path').forEach((x, i) => {
      if (!from.includes(i)) return x.remove();
      x.animate(
        [
          { strokeDashoffset: 1.2, opacity: 1, transform: 'none', easing: OUT },
          { strokeDashoffset: 0, opacity: 1, offset: 0.4 },
          {
            strokeDashoffset: 0,
            opacity: 0,
            transform: `translate(${i < 3 ? -16 : 16}px, -9px)`,
          },
        ],
        { duration: 1000, delay: 180 + (i % 3) * 190, fill: 'both' },
      );
    });
    // thrown up, pulled down, one bounce for the heavy ones. they stay on the ground
    all('.fly').forEach((x) => {
      const part = x.classList.contains('part'),
        lean = which === 1 ? 0 : which === 0 ? 26 : -26,
        far = lean + (Math.random() - 0.5) * (part ? 150 : 210),
        high = 40 + Math.random() * (part ? 50 : 74),
        spin = part ? (Math.random() - 0.5) * 900 : 0,
        rest = part ? -3.5 : 0.5,
        ms = 420 + high * 5;
      const at = (t: number, h: number, squash = 1) =>
        `translate(${(far * t).toFixed(1)}px, ${(rest - h).toFixed(1)}px) rotate(${(spin * t).toFixed(0)}deg) scale(1, ${squash})`;
      const arc = Array.from({ length: 9 }, (_, i) => {
        const t = i / 8;
        return { transform: at(t * 0.85, 12 * (1 - t) + high * 4 * t * (1 - t)), offset: t * 0.75 };
      });
      x.animate(
        [
          ...arc,
          { transform: at(0.93, part ? 9 : 0, part ? 1 : 0.4), offset: 0.87 },
          { transform: at(1, 0, part ? 1 : 0.4), offset: 1 },
        ],
        { duration: ms, fill: 'both' },
      );
    });
  }
}
