// Recording page for the landing film (#/studio). Not linked anywhere: showcase/film.mjs drives it
// in a headless browser and grabs every frame.
import * as T from 'three';
import { Arena3D } from '../world/arena3d';
import { Bout, type Side } from '../replay/engine';
import { type FullData, type MatchRec, loadBot } from '../data';
import { fingerprint } from '../replay/exact-math';

export const FILM_FPS = 30;
// drawn per film frame, film.mjs blends them for motion blur
export const SUBFRAMES = 2;
export type MatchPlan = {
  id: string;
  a: string;
  b: string;
  aSlot: number;
  seed: number;
  names: [string, string];
  colors: [string, string];
  winner: 'a' | 'b' | null;
  time: number;
  note: string;
};
// one row per film frame, for the left robot
export type FilmRow = { m: number; obs: number[]; trace: number[][]; t: number; r: number };
// film/loop.json
export type FilmManifest = {
  rendered: string;
  fps: number;
  frames: number;
  files: { hd: string; sd: string };
  poster: string;
  track: string;
  matches: (MatchPlan & { left: string; start: number; end: number })[];
};

// picks four real matches for the film. Two run past 30s when there are any, so the shrinking ring shows.
// a match is only used if replaying it here gives the recorded result.
export async function planMatches(data: FullData): Promise<MatchPlan[]> {
  const rank = new Map(data.standings.map((s, i) => [s.id, i])),
    E = (id: string) => data.byId.get(id)!,
    left = (m: MatchRec) => (m.aSlot === 0 ? m.a : m.b),
    right = (m: MatchRec) => (m.aSlot === 0 ? m.b : m.a);
  const winner = (m: MatchRec) => (m.winner === 'a' ? m.a : m.b),
    pair = (m: MatchRec) => [m.a, m.b].sort().join('|'),
    mine = (id: string) => E(id).kind !== 'agent',
    used = new Set<string>();
  const faithful = async (m: MatchRec) => {
    const side = async (id: string): Promise<Side> => ({
      name: E(id).name,
      color: E(id).color,
      net: await loadBot(E(id)),
    });
    const [A, B] = await Promise.all([side(m.a), side(m.b)]);
    const bout = new Bout(m.aSlot === 0 ? [A, B] : [B, A], m.seed);
    bout.seek(1e9);
    return (
      Math.abs(bout.time - m.time) < 0.002 &&
      (bout.sim.winner === null ? null : bout.sim.winner === m.aSlot ? 'a' : 'b') === m.winner
    );
  };
  const first = data.standings[0].id,
    second = data.standings[1]?.id,
    hand = data.entrants.find((e) => e.kind === 'human')?.id ?? first,
    plain = (m: MatchRec) => !E(left(m)).usesMemory,
    rankSum = (m: MatchRec) => rank.get(m.a)! + rank.get(m.b)!;
  const won = (m: MatchRec) => `${E(winner(m)).name} won in ${m.time.toFixed(1)} s`,
    late = (m: MatchRec) =>
      m.time > 30
        ? `Undecided at 30 s; ${E(winner(m)).name} won at ${m.time.toFixed(1)} s, after the ring had narrowed`
        : won(m);
  const slots: {
    who: (m: MatchRec) => boolean;
    lo: number;
    hi: number;
    note: (m: MatchRec) => string;
  }[] = [
    {
      who: (m) => plain(m) && right(m) === hand && winner(m) === hand && !mine(left(m)),
      lo: 10,
      hi: 20,
      note: (m) => `My network against an agent's: ${won(m)}`,
    },
    {
      who: (m) => plain(m) && [m.a, m.b].includes(first) && [m.a, m.b].includes(second),
      lo: 33,
      hi: 40,
      note: (m) => `First place against second. ${late(m)}`,
    },
    {
      who: (m) => plain(m) && !mine(m.a) && !mine(m.b),
      lo: 10,
      hi: 18,
      note: (m) => `Two agents' networks: ${won(m)}`,
    },
    { who: (m) => plain(m) && !mine(m.a) && !mine(m.b), lo: 33, hi: 38, note: late },
  ];
  const plan: MatchPlan[] = [],
    seen = new Map<string, number>(); // prefer robots not shown yet
  for (const [i, slot] of slots.entries()) {
    const outside = (m: MatchRec) =>
      m.time < slot.lo ? slot.lo - m.time : m.time > slot.hi ? m.time - slot.hi : 0;
    const ranked = (who: (m: MatchRec) => boolean) =>
      data.matches
        .filter((m) => !!m.winner && who(m) && !used.has(pair(m)))
        .map((m) => ({
          m,
          cost: outside(m) * 100 + ((seen.get(m.a) ?? 0) + (seen.get(m.b) ?? 0)) * 30 + rankSum(m),
        }))
        .sort((p, q) => p.cost - q.cost)
        .map((x) => x.m);
    let pick: MatchRec | undefined,
      generic = false,
      list = ranked(slot.who);
    if (!list.length) {
      list = ranked(plain);
      generic = true;
    }
    for (const m of list.slice(0, 40))
      if (await faithful(m)) {
        pick = m;
        break;
      }
    if (!pick) continue;
    used.add(pair(pick));
    for (const id of [pick.a, pick.b]) seen.set(id, (seen.get(id) ?? 0) + 1);
    const L = E(left(pick)),
      R = E(right(pick));
    plan.push({
      id: `match${i}`,
      a: pick.a,
      b: pick.b,
      aSlot: pick.aSlot,
      seed: pick.seed,
      names: [L.name, R.name],
      colors: [L.color, R.color],
      winner: pick.winner,
      time: pick.time,
      note: generic ? won(pick) : slot.note(pick),
    });
  }
  return plan;
}

// distance from (x, z) along (dx, dz) to the edge of a circle of radius r
const reach = (x: number, z: number, dx: number, dz: number, r: number) => {
  const b = x * dx + z * dz,
    c = x * x + z * z - r * r;
  return -b + Math.sqrt(Math.max(0, b * b - c));
};
const smooth = (a: number, b: number, x: number) => {
  const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};
// long matches play 4x faster in the middle, normal speed at the start and end
export const pace = (t: number, end: number) =>
  end < 24 ? 1 : 1 + 3 * smooth(6, 9, t) * (1 - smooth(end - 9, end - 6, t));
const FADE = 0.6,
  TAIL = 2.4; // seconds held after the match is decided
// keep the robots right of centre, away from the page text
const SHIFT = 0.15,
  DROP = 0.06;
// bot page clips: the viewer's shape (16 by 8.4), held 1.5 s after the end
const CLIP = { w: 1280, h: 672, tail: 1.5 };
// camera angle, drift and follow time (seconds) for each match
const ANGLES = [0.62, -0.3, -0.95, 4.8],
  DRIFT = [0.045, -0.04, 0.05, -0.035],
  FOLLOW = [0.55, 0.25, 0.55, 0.4];

export function studio(app: HTMLElement, data: FullData) {
  document.body.classList.add('studio');
  app.innerHTML =
    '<canvas id="studio" style="position:fixed;left:0;top:0;width:1920px;height:1080px;z-index:99"></canvas><div id="fade" style="position:fixed;left:0;top:0;width:1920px;height:1080px;z-index:100;background:#000;opacity:1;pointer-events:none"></div>';
  const canvas = app.querySelector<HTMLCanvasElement>('#studio')!,
    fade = app.querySelector<HTMLElement>('#fade')!,
    step = 1 / (FILM_FPS * SUBFRAMES);
  let arena: Arena3D | null = null,
    plan: MatchPlan[] = [],
    mi = -1,
    bout: Bout | null = null,
    ticks = 0,
    local = 0,
    tail = 0,
    sub = 0,
    frameNo = 0,
    angle = 0;
  const mid = new T.Vector3(),
    pos = new T.Vector3(),
    look = new T.Vector3();
  let gap = 1;

  function goal(snap: boolean) {
    const a = arena!,
      b = bout!,
      p = a.botPosition(0),
      q = a.botPosition(1),
      g = Math.hypot(p.x - q.x, p.z - q.z),
      m = p.clone().lerp(q, g < 2.2 ? 0.5 : (0.5 * 2.2) / g);
    m.y = 0.2;
    const k = snap ? 1 : 1 - Math.exp(-step / FOLLOW[mi % FOLLOW.length]);
    mid.lerp(m, k);
    gap += (g - gap) * k;
    const az = angle + DRIFT[mi % DRIFT.length] * local,
      end = Math.max(b.time, plan[mi].time);
    const d = (2.9 + Math.min(gap, 2.4) * 0.8) * (1 - 0.14 * smooth(0, TAIL, tail)),
      el = 0.33;
    // stay over the ring, away from the trees. With no room to back away, go up instead
    let hx = Math.cos(az) * Math.cos(el) * d,
      hz = Math.sin(az) * Math.cos(el) * d;
    const flat = Math.hypot(hx, hz),
      room = reach(mid.x, mid.z, hx / flat, hz / flat, 5.2);
    const kept = Math.min(flat, Math.max(0.6, room));
    hx *= kept / flat;
    hz *= kept / flat;
    const close = mid.clone().add(new T.Vector3(hx, Math.sqrt(d * d - kept * kept) + 0.1, hz));
    const wd = 17.5,
      wel = 0.6,
      wide = new T.Vector3(
        Math.cos(az + 0.35) * Math.cos(wel) * wd,
        Math.sin(wel) * wd,
        Math.sin(az + 0.35) * Math.cos(wel) * wd,
      );
    // wide shot at the start of each match and while it's sped up
    const w = Math.max(1 - smooth(0.4, 3.6, local), (pace(b.time, end) - 1) / 3),
      e = w * w * (3 - 2 * w);
    pos.copy(close).lerp(wide, e);
    look.copy(mid).lerp(new T.Vector3(0, -0.3, 0), e);
  }
  function aim() {
    const a = arena!;
    a.camera.position.copy(pos);
    a.camera.lookAt(look);
    a.focus = pos.distanceTo(look);
    a.resize();
    a.camera.setViewOffset(1920, 1080, -SHIFT * 1920, -DROP * 1080, 1920, 1080);
  }
  async function begin(i: number) {
    const a = arena!,
      m = plan[i];
    mi = i;
    local = 0;
    tail = 0;
    ticks = 0;
    const mk = async (id: string): Promise<Side> => {
      const e = data.byId.get(id)!;
      return { name: e.name, color: e.color, net: await loadBot(e) };
    };
    const [A, B] = await Promise.all([mk(m.a), mk(m.b)]),
      sides: [Side, Side] = m.aSlot === 0 ? [A, B] : [B, A];
    a.setBots(sides.map((s) => s.color));
    a.resetTrails();
    a.resetPoses();
    bout = new Bout(sides, m.seed);
    // play ahead to find where the last push goes. If it runs at the camera the robots would pass
    // under it, so film from the other side
    const ahead = new Bout(sides, m.seed);
    ahead.seek(1e9);
    const out = ahead.sim.bots.find((x) => !x.alive),
      push = out ? Math.atan2(out.y, out.x) : 0;
    angle = ANGLES[i % ANGLES.length];
    if (out && Math.cos(angle - push) > 0.3) angle = push + Math.PI;
    a.sync(bout.sim, 0, 0);
    goal(true);
    aim();
  }
  const api = {
    plan: () => planMatches(data),
    fingerprint: () => fingerprint(),
    async setup(matches: MatchPlan[]) {
      plan = matches;
      arena ??= new Arena3D(canvas, { depthOfField: true, film: { pixelRatio: 2, step } });
      arena.showSensors = false;
      arena.showTrails = false;
      while (!arena.ready) await new Promise((r) => setTimeout(r, 200));
      await begin(0);
      frameNo = 0;
      sub = 0;
      for (let i = 0; i < 6; i++) {
        arena.render();
        await new Promise((r) => requestAnimationFrame(r));
      } // let the shaders compile first
      return true;
    },
    // run a match without drawing, to check it against the recorded result
    async simulate(match: { a: string; b: string; aSlot: number; seed: number }) {
      const mk = async (id: string): Promise<Side> => {
        const e = data.byId.get(id)!;
        return { name: e.name, color: e.color, net: await loadBot(e) };
      };
      const [A, B] = await Promise.all([mk(match.a), mk(match.b)]);
      const b = new Bout(match.aSlot === 0 ? [A, B] : [B, A], match.seed);
      b.seek(1e9);
      const rec = data.matches.find(
        (m) =>
          m.a === match.a && m.b === match.b && m.seed === match.seed && m.aSlot === match.aSlot,
      );
      return { time: +b.time.toFixed(3), recorded: rec?.time ?? null };
    },
    async frame(draw = true) {
      // draw = false skips drawing, for quick previews
      const a = arena!,
        b = bout!,
        r3 = (v: number) => Math.round(v * 1000) / 1000,
        r2 = (v: number) => Math.round(v * 100) / 100;
      const speed = pace(b.time, plan[mi].time);
      if (!b.done) {
        ticks += speed * 60 * step;
        b.seek(Math.floor(ticks));
      } else tail += step;
      local += step;
      a.sync(b.sim, step * speed, 0);
      goal(false);
      aim();
      const out = Math.min(1, local / FADE, Math.max(0, (TAIL - tail) / FADE));
      fade.style.opacity = String(1 - out * out * (3 - 2 * out));
      if (draw) a.render();
      const last = ++sub % SUBFRAMES === 0;
      let rec: FilmRow | null = null,
        poster = false;
      if (last) {
        rec = {
          m: mi,
          obs: b.sim.observe(0).map(r3),
          trace: (b.traces[0] ?? []).map((layer) => layer.map(r2)),
          t: r3(b.time),
          r: r3(b.sim.radius),
        };
        poster = mi === 0 && frameNo === Math.round(6.5 * FILM_FPS);
        frameNo++;
      }
      let more = true;
      if (b.done && tail >= TAIL) {
        if (mi + 1 < plan.length) await begin(mi + 1);
        else more = false;
      }
      return { more, rec, poster, match: mi };
    },
  };
  // clips for the bot pages (showcase/clips.mjs), with the live viewer's camera
  let clip: { bout: Bout; ticks: number; az: number; tail: number } | null = null;
  const clipApi = {
    async clipStart(m: { a: string; b: string; aSlot: number; seed: number }) {
      canvas.style.width = `${CLIP.w}px`;
      canvas.style.height = `${CLIP.h}px`;
      fade.style.opacity = '0';
      arena ??= new Arena3D(canvas, { film: { pixelRatio: 1.5, step: 1 / FILM_FPS } });
      arena.showSensors = false;
      while (!arena.ready) await new Promise((r) => setTimeout(r, 200));
      const mk = async (id: string): Promise<Side> => {
        const e = data.byId.get(id)!;
        return { name: e.name, color: e.color, net: await loadBot(e) };
      };
      const [A, B] = await Promise.all([mk(m.a), mk(m.b)]),
        sides: [Side, Side] = m.aSlot === 0 ? [A, B] : [B, A];
      arena.setBots(sides.map((x) => x.color));
      arena.resetTrails();
      arena.resetPoses();
      clip = { bout: new Bout(sides, m.seed), ticks: 0, az: 0.6, tail: 0 };
      for (let i = 0; i < 6; i++) {
        clipFrame(false);
        await new Promise((r) => requestAnimationFrame(r));
      } // let the shaders compile first
      Object.assign(clip, { bout: new Bout(sides, m.seed), ticks: 0, az: 0.6, tail: 0 });
      arena.resetTrails();
      arena.resetPoses();
      return true;
    },
    // one video frame: the match moves on 2 ticks (60 ticks a second, 30 frames a second)
    clipFrame: () => clipFrame(true),
  };
  function clipFrame(advance: boolean) {
    const a = arena!,
      c = clip!,
      dt = 1 / FILM_FPS;
    if (advance) {
      if (c.bout.done) c.tail += dt;
      c.ticks += 60 / FILM_FPS;
      c.bout.seek(c.ticks);
      c.az += dt * 0.05;
    }
    a.sync(c.bout.sim, advance ? dt : 0, 0);
    const d = 15.5;
    a.camera.position.set(Math.sin(c.az) * d * 0.78, d * 0.62, Math.cos(c.az) * d * 0.78);
    a.camera.lookAt(0, 0, 0);
    a.render();
    return { more: !(c.bout.done && c.tail >= CLIP.tail), time: c.bout.time };
  }
  Object.assign(api, clipApi);
  // the light of the island (showcase/light.mjs), only on this computer
  if (import.meta.env.DEV)
    Object.assign(api, {
      async bake() {
        const { bake } = await import('../world/bake');
        arena ??= new Arena3D(canvas, { film: { pixelRatio: 1, step: 0 } });
        while (!arena.ready) await new Promise((r) => setTimeout(r, 200));
        return bake(arena);
      },
      // the pictures for browsers without 3D (showcase/still.mjs)
      async still() {
        const { STILL } = await import('../replay/still'),
          { eye, at, zoom, robot } = STILL,
          a = new Arena3D(canvas, { film: { pixelRatio: 1, step: 0 } }),
          size = (w: number, h: number) => {
            canvas.style.width = `${w}px`;
            canvas.style.height = `${h}px`;
          },
          look = (arena: Arena3D, angle: number) => {
            arena.camera.position.set(...eye);
            arena.camera.lookAt(...at);
            arena.camera.fov = angle;
            arena.camera.updateProjectionMatrix();
          },
          picture = (c: HTMLCanvasElement) => c.toDataURL('image/png').split(',')[1];
        while (!a.ready) await new Promise((r) => setTimeout(r, 200));
        a.hideBots();
        a.hideRope();
        const rings: Record<string, string> = {};
        for (const name of ['ring', 'ring-tall'] as const) {
          const [w, h] = STILL[name];
          size(w, h);
          look(a, (Math.atan(h / 2 / zoom) * 360) / Math.PI);
          for (let i = 0; i < 4; i++) a.render();
          rings[name] = picture(canvas);
        }
        a.dispose();
        // the robot from every side, once without its colour and once in white
        const small = document.createElement('canvas');
        small.style.cssText = `position:fixed;left:0;top:0;width:${robot.size * 2}px;height:${robot.size * 2}px`;
        document.body.append(small);
        const b = new Arena3D(small, { light: true });
        while (!b.ready) await new Promise((r) => setTimeout(r, 200));
        b.onlyBot();
        const sheets = ['#000', '#fff'].map((color) => {
          const c = document.createElement('canvas'),
            g = c.getContext('2d')!;
          c.width = robot.size * robot.across;
          c.height = robot.size * Math.ceil(robot.sides / robot.across);
          g.imageSmoothingQuality = 'high';
          b.setBots([color, color]);
          for (let k = 0; k < robot.sides; k++) {
            b.turnBot((k / robot.sides) * Math.PI * 2);
            look(b, (Math.atan(robot.view / 2 / Math.hypot(...eye)) * 360) / Math.PI);
            b.render();
            g.drawImage(
              small,
              (k % robot.across) * robot.size,
              Math.floor(k / robot.across) * robot.size,
              robot.size,
              robot.size,
            );
          }
          return picture(c);
        });
        b.dispose();
        return { ...rings, plain: sheets[0], white: sheets[1] };
      },
    });
  (window as unknown as { __studio?: typeof api & typeof clipApi }).__studio = api as typeof api &
    typeof clipApi;
  return () => {
    document.body.classList.remove('studio');
    arena?.dispose();
  };
}
