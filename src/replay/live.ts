// the live view of a match, in 3D. it starts with as much detail as this computer should manage, and
// goes one step lighter if that is too slow. shared by the replay viewer, the arena and Drive
import type { Arena3D } from '../world/arena3d';
import type { Simulation } from './sim';
import { StillStage } from './still';

type Stage = {
  showSensors: boolean;
  setBots(colors: string[]): void;
  resetTrails(): void;
  resetPoses(): void;
  sync(sim: Simulation, dt: number, focus: number): void;
  render(): void;
  dispose(): void;
};
// full: everything. light: the same island with smaller pictures and no effects over the picture.
// still: no 3D at all, a photo of the ring with pictures of the robots
type View = 'full' | 'light' | 'still';
const LIGHTER: Record<View, View> = { full: 'light', light: 'still', still: 'still' };
const WAIT = 15000; // longest wait for the island before a match starts without it (ms)

let gpu: string | null | undefined; // null: no 3D here
// asked once, and the test context is released so it does not count against the browser's limit
const graphics = () => {
  if (gpu !== undefined) return gpu;
  gpu = null;
  try {
    const gl = document.createElement('canvas').getContext('webgl2');
    if (gl) {
      const info = gl.getExtension('WEBGL_debug_renderer_info');
      gpu = String(gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
      gl.getExtension('WEBGL_lose_context')?.loseContext();
    }
  } catch {
    // no 3D
  }
  return gpu;
};
// a phone that runs out of memory reloads the page without a word. this note is there while the 3D
// view is on screen, so finding it at the start means that happened, and the next try is lighter
const NOTE = '3d-open';
const remember = (view: View | null) => {
  try {
    if (view) sessionStorage.setItem(NOTE, view);
    else sessionStorage.removeItem(NOTE);
  } catch {
    // no storage
  }
};
let best: View | null = null; // what worked last on this visit
function choose(): View {
  if (best) return best;
  const asked = new URLSearchParams(location.search).get('view') as View | null; // for testing
  if (asked && asked in LIGHTER) return (best = asked);
  const name = graphics();
  // without a graphics card the 3D view would manage a few frames a second
  if (name === null || /swiftshader|llvmpipe|software|basic render/i.test(name))
    return (best = 'still');
  const { deviceMemory = 8, hardwareConcurrency = 8 } = navigator as Navigator & {
    deviceMemory?: number;
  };
  best =
    matchMedia('(pointer: coarse)').matches || deviceMemory <= 4 || hardwareConcurrency <= 4
      ? 'light'
      : 'full';
  try {
    const crashed = sessionStorage.getItem(NOTE) as View | null;
    if (crashed && crashed in LIGHTER) best = LIGHTER[crashed];
  } catch {
    // no storage
  }
  return best;
}
// stands in when the view was closed while the 3D code was still loading
const NO_STAGE: Stage = {
  showSensors: false,
  setBots() {},
  resetTrails() {},
  resetPoses() {},
  sync() {},
  render() {},
  dispose() {},
};

// a taller lens for narrow screens, so the same width of ring stays in view
const wide = (fov: number, k: number) =>
  Math.min(74, (Math.atan(Math.tan((fov * Math.PI) / 360) * k) * 360) / Math.PI);

export class LiveView {
  stage: Stage | null = null;
  drag = true; // turn the ring by dragging
  chase: number | null = null; // follow this robot from behind instead
  private seen = { x: 0, y: 0, a: 0, fresh: true };
  private az = 0.6;
  private dragging = false;
  private sensors = false;
  private colors: string[] = [];
  private dressed: Stage | null = null; // the stage that already shows these colours
  private pending: Promise<Stage> | null = null;
  private changing = false; // another view is being prepared
  private lost = false; // the browser took the picture away
  private losses = 0;
  private disposed = false;
  private inView = true;
  private view: IntersectionObserver;
  // el: the .stage box. canvas: the canvas inside it
  constructor(
    private el: HTMLElement,
    private canvas: HTMLCanvasElement,
  ) {
    this.view = new IntersectionObserver((es) => (this.inView = es.at(-1)!.isIntersecting));
    this.view.observe(el);
    el.addEventListener('pointerdown', (e) => {
      if (!this.drag || this.still || (e.target as Element).closest('button, a')) return;
      this.dragging = true;
      el.setPointerCapture(e.pointerId);
    });
    const drop = () => (this.dragging = false);
    el.addEventListener('pointerup', drop);
    el.addEventListener('pointercancel', drop);
    el.addEventListener('pointermove', (e) => {
      if (this.dragging) this.az -= e.movementX * 0.008;
    });
    document.addEventListener('visibilitychange', this.seenOrNot);
    addEventListener('pagehide', this.left);
  }
  // away from the page is no crash, whatever happens there
  private seenOrNot = () => {
    if (this.stage) remember(document.hidden ? null : best);
  };
  private left = () => remember(null);
  get still() {
    return this.stage instanceof StillStage;
  }
  // the match waits while there is no picture
  get held() {
    return this.lost;
  }
  get showSensors() {
    return this.sensors;
  }
  set showSensors(on: boolean) {
    this.sensors = on;
    if (this.stage) this.stage.showSensors = on;
  }
  // one build only, even if called again while the 3D code is still loading
  ready(): Promise<Stage> {
    if (this.stage) return Promise.resolve(this.stage);
    return (this.pending ??= this.build(choose(), this.canvas).then((stage) => {
      if (this.disposed) {
        stage.dispose();
        return NO_STAGE;
      }
      this.show(stage);
      return stage;
    }));
  }
  // wait for the island too. on a very slow line, start without it
  async whole() {
    await this.ready();
    const since = performance.now();
    while (!this.disposed && performance.now() - since < WAIT) {
      const s = this.stage!;
      if (!this.changing && (!('ready' in s) || s.ready)) return;
      await new Promise((go) => setTimeout(go, 50));
    }
  }
  private async build(view: View, canvas: HTMLCanvasElement): Promise<Stage> {
    best = view;
    if (view === 'still') return new StillStage(canvas);
    try {
      const { Arena3D } = await import('../world/arena3d');
      if (this.disposed) return NO_STAGE; // the page was left while loading
      remember(view);
      const a = new Arena3D(canvas, { light: view === 'light' });
      a.onSlow = () => this.stage === a && this.change(LIGHTER[view]);
      // phones take the 3D view away from pages in the background, or when memory is short
      canvas.addEventListener(
        'webglcontextlost',
        () => {
          if (this.disposed || this.stage !== a) return;
          this.lost = true;
          this.change(document.hidden || !this.losses++ ? view : LIGHTER[view]);
        },
        { once: true },
      );
      return a;
    } catch (err) {
      console.warn('This 3D view could not start:', view, err);
      return this.disposed ? NO_STAGE : this.build(LIGHTER[view], this.blank(canvas));
    }
  }
  // a canvas keeps the kind of picture it started with, so every new view gets its own
  private blank(old: HTMLCanvasElement) {
    const fresh = old.cloneNode() as HTMLCanvasElement;
    old.before(fresh); // same place, below the old one
    if (old !== this.canvas || !this.stage) old.remove();
    if (old === this.canvas && !this.stage) this.canvas = fresh;
    return fresh;
  }
  // prepares another view below the one that is showing, and swaps them when it is complete
  private async change(view: View) {
    if (this.changing || this.disposed) return;
    this.changing = true;
    while (document.hidden && !this.disposed) await new Promise((go) => setTimeout(go, 200));
    if (this.disposed) return;
    let stage = await this.build(view, this.blank(this.canvas));
    const since = performance.now();
    while ('ready' in stage && !stage.ready && !this.disposed && performance.now() - since < WAIT) {
      if ('renderer' in stage && (stage as Arena3D).renderer.getContext().isContextLost()) {
        stage.dispose();
        stage = await this.build(LIGHTER[view], this.blank((stage as Arena3D).canvas));
      }
      await new Promise((go) => setTimeout(go, 50));
    }
    this.changing = false;
    if (this.disposed) return stage.dispose();
    this.show(stage);
  }
  private show(stage: Stage) {
    const old = this.stage,
      canvas = (stage as Arena3D | StillStage).canvas;
    this.stage = stage;
    if (stage === NO_STAGE) return;
    if (this.canvas !== canvas) {
      canvas.hidden = this.canvas.hidden;
      this.canvas.remove();
      this.canvas = canvas;
    }
    old?.dispose();
    this.lost = false;
    this.el.classList.toggle('fixed', this.still);
    if (this.still) remember(null);
    stage.showSensors = this.sensors;
    if (this.colors.length) this.setBots(this.colors);
  }
  setBots(colors: string[]) {
    if (this.stage && this.dressed === this.stage && colors.join() === this.colors.join()) return;
    this.colors = colors;
    this.stage?.setBots(colors);
    this.dressed = this.stage;
  }
  reset() {
    this.seen.fresh = true;
    this.stage?.resetTrails();
    this.stage?.resetPoses();
  }
  set hidden(on: boolean) {
    this.canvas.hidden = on;
  }
  // draw one frame. turning: the camera drifts slowly around the ring
  frame(sim: Simulation, dt: number, turning: boolean) {
    const stage = this.stage;
    if (!stage || this.lost) return;
    if (turning && !this.dragging) this.az += dt * 0.05;
    stage.sync(sim, dt, 0);
    if (!this.inView) return;
    if ('camera' in stage) {
      const cam = (stage as Arena3D).camera,
        shape = this.canvas.clientWidth / Math.max(1, this.canvas.clientHeight);
      if (this.chase !== null && sim.bots[this.chase]) this.follow(cam, sim, dt, shape);
      else {
        const d = 15.5;
        cam.position.set(Math.sin(this.az) * d * 0.78, d * 0.62, Math.cos(this.az) * d * 0.78);
        cam.lookAt(0, 0, 0);
        this.lens(cam, shape < 1.5 ? wide(36, 1.5 / shape) : 36);
      }
    }
    stage.render();
  }
  private lens(cam: Arena3D['camera'], fov: number) {
    if (Math.abs(cam.fov - fov) < 0.05) return;
    cam.fov = fov;
    cam.updateProjectionMatrix();
  }
  // behind and above one robot, swinging round smoothly as it turns
  private follow(cam: Arena3D['camera'], sim: Simulation, dt: number, shape: number) {
    const b = sim.bots[this.chase!],
      s = this.seen,
      k = s.fresh ? 1 : 1 - Math.exp(-dt / 0.24),
      near = s.fresh ? 1 : 1 - Math.exp(-dt / 0.09);
    s.fresh = false;
    if (b.alive) {
      const turn = b.angle - s.a;
      s.a += Math.atan2(Math.sin(turn), Math.cos(turn)) * k;
      s.x += (b.x - s.x) * near;
      s.y += (b.y - s.y) * near;
    }
    const ux = -Math.cos(s.a),
      uz = -Math.sin(s.a),
      BACK = 5.2;
    // with no room behind (the trees start at the ring's edge), go up instead
    const along = s.x * ux + s.y * uz,
      room = -along + Math.sqrt(Math.max(0, along * along - s.x * s.x - s.y * s.y + 5.7 * 5.7)),
      back = Math.min(BACK, Math.max(1.6, room));
    cam.position.set(s.x + ux * back, 2.7 + (BACK - back) * 0.85, s.y + uz * back);
    cam.lookAt(s.x - ux * 2.15, 0.25, s.y - uz * 2.15);
    this.lens(cam, shape < 1.3 ? wide(44, 1.3 / shape) : 44);
  }
  dispose() {
    this.disposed = true;
    this.view.disconnect();
    document.removeEventListener('visibilitychange', this.seenOrNot);
    removeEventListener('pagehide', this.left);
    remember(null);
    this.stage?.dispose();
  }
}
