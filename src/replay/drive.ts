// a person driving: keys, thumb or gamepad in, wheel powers out.
// every decision is one of 225 stick positions, so a short log replays the match exactly
import { clamp, type Action } from './sim';

const LEVELS = 7; // each stick axis runs from -7 to 7
const TURN = 0.315; // full steering at full wheel power spins far too fast to control by hand
const REST = LEVELS * 15 + LEVELS;
// key strengths. visitors get these; the test panel on Drive (#/drive?tune=1) can change them
export const NORMAL = { forward: 1, reverse: 1, left: 0.65, right: 0.65, buildup: 1 };
export const TUNE = { ...NORMAL };
// stored with every recorded match, which only replays with the strengths it was driven with.
// add one whenever TURN or NORMAL changes, and add the new strengths to showcase/people.ts
export const CONTROLS = 1;

export const wheelsOf = (code: number): Action => {
  const f = Math.floor(code / 15) - LEVELS,
    s = (code % 15) - LEVELS;
  const drive = (f / LEVELS) * (f > 0 ? TUNE.forward : TUNE.reverse),
    turn = (s / LEVELS) * TURN * (s > 0 ? TUNE.right : TUNE.left);
  return [clamp(drive - turn), clamp(drive + turn)];
};
const toward = (from: number, to: number, by: number) =>
  from < to ? Math.min(to, from + by) : Math.max(to, from - by);

const KEYS: Record<string, 'up' | 'down' | 'left' | 'right'> = {
  ArrowUp: 'up',
  KeyW: 'up',
  ArrowDown: 'down',
  KeyS: 'down',
  ArrowLeft: 'left',
  KeyA: 'left',
  ArrowRight: 'right',
  KeyD: 'right',
};
export class Stick {
  private held = new Set<string>();
  private f = 0;
  private s = 0;
  thumb: { x: number; y: number } | null = null; // -1..1 on both axes, y up
  // true if the key is one of ours
  key(e: KeyboardEvent, down: boolean) {
    const k = KEYS[e.code];
    // letting go always counts, even with Alt or Ctrl down, or the key would stick
    if (!k || (down && (e.metaKey || e.ctrlKey || e.altKey))) return false;
    if (down) this.held.add(k);
    else this.held.delete(k);
    return true;
  }
  private pad() {
    for (const p of navigator.getGamepads?.() ?? [])
      if (p && Math.hypot(p.axes[0] ?? 0, p.axes[1] ?? 0) > 0.18)
        return { x: p.axes[0] ?? 0, y: -(p.axes[1] ?? 0) };
    return null;
  }
  release() {
    this.held.clear();
    this.thumb = null;
    this.f = this.s = 0;
  }
  // the stick position for one decision (20 a second)
  next(): number {
    const a = this.thumb ?? this.pad();
    if (a) {
      this.f = Math.round(clamp(a.y * 1.25) * LEVELS);
      this.s = Math.round(clamp(a.x) * LEVELS);
    } else {
      const on = (k: string) => (this.held.has(k) ? LEVELS : 0);
      // keys ramp up over about a tenth of a second, so a tap is a nudge
      this.f = toward(this.f, on('up') - on('down'), 4 * TUNE.buildup);
      this.s = toward(this.s, on('right') - on('left'), 3 * TUNE.buildup);
    }
    return (Math.round(this.f) + LEVELS) * 15 + Math.round(this.s) + LEVELS;
  }
}

// the log as text for a link: runs of the same position, as base64
export function packLog(log: number[]): string {
  const bytes: number[] = [];
  for (let i = 0; i < log.length;) {
    let n = 1;
    while (n < 255 && log[i + n] === log[i]) n++;
    bytes.push(log[i], n);
    i += n;
  }
  return btoa(String.fromCharCode(...bytes))
    .replace(/\+/g, '-')
    .replace(/\//g, '_')
    .replace(/=+$/, '');
}
export function unpackLog(text: string): number[] | null {
  try {
    const raw = atob(text.replace(/-/g, '+').replace(/_/g, '/')),
      log: number[] = [];
    if (!raw.length || raw.length % 2) return null;
    for (let i = 0; i < raw.length; i += 2) {
      const code = raw.charCodeAt(i),
        n = raw.charCodeAt(i + 1);
      if (code > 224 || !n || log.length + n > 1000) return null;
      for (let k = 0; k < n; k++) log.push(code);
    }
    return log;
  } catch {
    return null;
  }
}
export const atRest = REST;
