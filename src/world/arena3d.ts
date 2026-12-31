// the 3D view: island, ring and robots. it only draws what the sim says.
// most of the work is done ahead of time (showcase/island.mjs, showcase/light.mjs), so that a phone
// only has to draw a small scene once per frame
import * as T from 'three';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { BokehPass } from 'three/examples/jsm/postprocessing/BokehPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import { GTAOPass } from 'three/examples/jsm/postprocessing/GTAOPass.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import { ShaderPass } from 'three/examples/jsm/postprocessing/ShaderPass.js';
import { random, type Simulation } from '../replay/sim';
import { SUN, LIGHT, reflections } from './lighting';
import { buildPhotoWorld, NEAR } from './world-photo';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
const LAMPS = [
  [-4.6, 4.4],
  [4.7, -4.3],
  [-4.4, -4.6],
  [5.2, 3.9],
] as const;
const RING = 5;
let capped = false; // this browser runs at 30 fps whatever is drawn
type Bot3D = {
  group: T.Group;
  wheels: T.Object3D[];
  lidar: T.Object3D;
  core: T.MeshStandardMaterial;
  scan: T.Object3D;
  blob: T.Mesh;
  spin: number[];
  paint: T.Color[]; // everything in the robot's own colour
};
const flat = (color: string, o: Partial<T.MeshStandardMaterialParameters> = {}) =>
  new T.MeshStandardMaterial({ color, roughness: 0.8, ...o });

// one mesh per material: the parts of a group that never move against each other
function fuse(group: T.Object3D) {
  group.updateMatrixWorld(true);
  const home = group.matrixWorld.clone().invert(),
    kinds = new Map<string, T.Mesh[]>();
  const visit = (o: T.Object3D) => {
    for (const c of o.children) {
      if ((c as T.Mesh).isMesh) {
        const m = c as T.Mesh,
          k = `${(m.material as T.Material).uuid}|${m.castShadow}|${m.receiveShadow}`;
        kinds.set(k, [...(kinds.get(k) ?? []), m]);
      } else if (!c.userData.moves) visit(c);
    }
  };
  visit(group);
  for (const list of kinds.values()) {
    if (list.length < 2) continue;
    const geo = mergeGeometries(
      list.map((m) => m.geometry.applyMatrix4(home.clone().multiply(m.matrixWorld))),
    );
    const one = new T.Mesh(geo, list[0].material);
    one.castShadow = list[0].castShadow;
    one.receiveShadow = list[0].receiveShadow;
    for (const m of list) m.removeFromParent();
    group.add(one);
  }
}

export class Arena3D {
  renderer: T.WebGLRenderer;
  scene = new T.Scene();
  camera = new T.PerspectiveCamera(36, 1, 0.1, 220);
  private bots: Bot3D[] = [];
  private trails: { line: T.Line; pts: Float32Array; n: number }[] = [];
  private outZone: T.Mesh;
  private rope: T.Mesh;
  private lastRadius = -1;
  private sensors = new T.Group();
  private toOpp: T.Line;
  private toCentre: T.Line;
  showSensors = false;
  showTrails = true;
  private composer: EffectComposer | null = null;
  private bokeh: BokehPass | null = null;
  private ao: GTAOPass | null = null;
  private blobTex: T.Texture;
  private sun = new T.DirectionalLight('#ffc7b2', 0.8);
  private still: T.WebGLRenderTarget | null = null; // the shadows of everything that never moves
  private haze?: () => void;
  private clock = 0;
  private lastRender = 0;
  private disposed = false;
  private frame2 = 0;
  private marked = -1; // the last tick that is in the trails
  private sizedW = 0;
  private sizedH = 0;
  private sizedPr = 0;
  private budget: number; // pixels per frame
  private quality = 1; // share of them that is drawn
  private times: number[] = [];
  private since = 0;
  private calm = 0; // seconds or so without trouble
  private raised = 0;
  ready = false;
  private world: ReturnType<typeof buildPhotoWorld>;
  private film: { pixelRatio: number; step: number } | null;
  // focus distance for depth of field
  focus = 12;
  // called when this computer cannot keep up, so the page can switch to something lighter
  onSlow?: () => void;
  // light: for phones and slower computers. smaller pictures, and no effects drawn over the finished
  // picture: the glow of the lanterns is a sprite, and corners are not darkened
  constructor(
    public canvas: HTMLCanvasElement,
    readonly opts: {
      light?: boolean;
      depthOfField?: boolean;
      film?: { pixelRatio: number; step: number };
    } = {},
  ) {
    this.film = opts.film ?? null;
    const light = !!opts.light,
      r = (this.renderer = new T.WebGLRenderer({
        canvas,
        antialias: light, // otherwise the picture is smoothed before the effects
        powerPreference: 'high-performance',
      }));
    this.budget = this.film ? 1e9 : light ? 0.9e6 : 1.5e6;
    r.shadowMap.enabled = true;
    r.shadowMap.autoUpdate = false;
    r.shadowMap.type = T.PCFShadowMap;
    r.toneMapping = T.ACESFilmicToneMapping;
    r.toneMappingExposure = 1.16;
    this.camera.layers.enable(NEAR);
    const shine = reflections(r);
    this.scene.environment = shine.target.texture;
    this.scene.environmentIntensity = 1.5;
    const fog = new T.Color().setRGB(...LIGHT.fog);
    this.scene.background = fog;
    this.scene.fog = new T.Fog(fog, 24, 95);
    const sun = this.sun,
      sharp = this.film ? 4096 : light ? 1024 : 2048;
    sun.position.copy(SUN).multiplyScalar(20);
    sun.castShadow = true;
    sun.shadow.mapSize.set(sharp, sharp);
    Object.assign(sun.shadow.camera, {
      left: -11,
      right: 11,
      top: 11,
      bottom: -11,
      near: 1,
      far: 42,
    });
    sun.shadow.radius = light ? 2.5 : 5;
    sun.shadow.bias = -0.0005;
    sun.shadow.normalBias = 0.03;
    this.scene.add(sun);
    const add = (
      geo: T.BufferGeometry,
      mat: T.Material,
      x = 0,
      y = 0,
      z = 0,
      parent: T.Object3D = this.scene,
      shadow = true,
    ) => {
      const m = new T.Mesh(geo, mat);
      m.position.set(x, y, z);
      m.castShadow = shadow;
      m.receiveShadow = true;
      parent.add(m);
      return m;
    };
    const rng = random(721);
    // the island loads in the background
    const world = (this.world = buildPhotoWorld(
      rng,
      LAMPS,
      this.film ? 'film' : light ? 'light' : 'full',
      () => {
        if (this.disposed) return;
        if (world.light.image) shine.draw(world.light);
        world.light.dispose();
        this.finish();
      },
    ));
    this.scene.add(world.island);
    const mat = add(
      new T.CircleGeometry(RING + 0.3, 96),
      world.mat,
      0,
      0.001,
      0,
      this.scene,
      false,
    );
    mat.rotation.x = -Math.PI / 2;
    for (const rr of [1, 1.75, 3, 4]) {
      const g = new T.Mesh(
        new T.RingGeometry(rr - 0.008, rr + 0.008, 96),
        new T.MeshBasicMaterial({ color: rr === 1.75 ? '#7c8ba3' : '#48566a' }),
      );
      g.rotation.x = -Math.PI / 2;
      g.position.y = 0.005;
      this.scene.add(g);
    }
    for (const x of [-1.1, 1.1])
      add(new T.BoxGeometry(0.07, 0.012, 0.85), flat('#e9e4d2'), x, 0.007, 0, this.scene, false); // start lines
    const ticks: [T.BufferGeometry[], T.BufferGeometry[]] = [[], []];
    for (let i = 0; i < 64; i++) {
      const a = (i * Math.PI) / 32,
        big = i % 8 === 0;
      const t = new T.BoxGeometry(big ? 0.07 : 0.035, 0.03, big ? 0.26 : 0.12);
      t.rotateY(-a + Math.PI / 2);
      t.translate(Math.cos(a) * 5.52, 0, Math.sin(a) * 5.52);
      ticks[big ? 1 : 0].push(t);
    }
    ticks.forEach((g, k) =>
      add(mergeGeometries(g), flat(k ? '#e9e4d2' : '#6d7a88'), 0, 0, 0, this.scene, false),
    );
    this.outZone = new T.Mesh(
      new T.RingGeometry(RING - 0.001, RING, 96),
      new T.MeshBasicMaterial({
        color: '#ff6a3d',
        transparent: true,
        opacity: 0.24,
        side: T.DoubleSide,
      }),
    );
    this.outZone.rotation.x = -Math.PI / 2;
    this.outZone.position.y = 0.007;
    this.scene.add(this.outZone);
    this.rope = add(
      new T.TorusGeometry(RING, 0.065, this.film ? 20 : 10, 180),
      world.rope,
      0,
      0.04,
      0,
    );
    this.rope.rotation.x = Math.PI / 2;
    this.rope.userData.moves = true;
    // a real light in each lantern
    for (const [x, z] of LAMPS) {
      const p = new T.PointLight('#ffb878', 11, 8, 1.9);
      p.position.set(x, 0.92, z);
      this.scene.add(p);
    }
    if (light) this.addGlow();
    // shadow blob under each robot
    const c = document.createElement('canvas');
    c.width = c.height = 128;
    const g2 = c.getContext('2d')!;
    const grad = g2.createRadialGradient(64, 64, 8, 64, 64, 64);
    grad.addColorStop(0, 'rgba(0,0,0,.62)');
    grad.addColorStop(0.55, 'rgba(0,0,0,.28)');
    grad.addColorStop(1, 'rgba(0,0,0,0)');
    g2.fillStyle = grad;
    g2.fillRect(0, 0, 128, 128);
    this.blobTex = new T.CanvasTexture(c);
    const lineMat = (col: string) =>
      new T.LineBasicMaterial({ color: col, transparent: true, opacity: 0.95 });
    this.toOpp = new T.Line(
      new T.BufferGeometry().setFromPoints([new T.Vector3(), new T.Vector3()]),
      lineMat('#ff6a3d'),
    );
    this.toCentre = new T.Line(
      new T.BufferGeometry().setFromPoints([new T.Vector3(), new T.Vector3()]),
      lineMat('#8fb8ff'),
    );
    this.sensors.add(this.toOpp, this.toCentre);
    this.sensors.visible = false;
    this.scene.add(this.sensors);
    // after the picture: darker corners (ambient occlusion), depth of field, bloom, tone mapping
    if (!light) {
      const c = (this.composer = new EffectComposer(
        r,
        new T.WebGLRenderTarget(4, 4, {
          type: T.HalfFloatType,
          samples: 2,
          depthTexture: new T.DepthTexture(4, 4, T.UnsignedIntType),
        }),
      ));
      c.addPass(new RenderPass(this.scene, this.camera));
      // it reads the depth of the picture just drawn, so the island is not drawn again for it
      const ao = (this.ao = new GTAOPass(this.scene, this.camera, 4, 4));
      ao.setGBuffer(c.readBuffer.depthTexture!, undefined as unknown as T.Texture);
      const shade = ao.render.bind(ao);
      ao.render = (renderer, write, read, dt, mask) => {
        for (const m of [ao.gtaoMaterial, ao.pdMaterial])
          m.uniforms.tDepth.value = read.depthTexture;
        shade(renderer, write, read, dt, mask);
      };
      ao.blendIntensity = 0.85;
      ao.updateGtaoMaterial({
        radius: 0.35,
        distanceExponent: 1.4,
        thickness: 1,
        scale: 1.1,
        samples: this.film ? 16 : 8,
      });
      c.addPass(ao);
      if (opts.depthOfField) {
        this.bokeh = new BokehPass(this.scene, this.camera, {
          focus: 12,
          aperture: 0.00045,
          maxblur: 0.0045,
        });
        c.addPass(this.bokeh);
      }
      // clear NaN pixels first or the bloom smears them everywhere
      c.addPass(
        new ShaderPass({
          uniforms: { tDiffuse: { value: null } },
          vertexShader:
            'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
          fragmentShader:
            'uniform sampler2D tDiffuse; varying vec2 vUv; void main(){ vec4 c = texture2D(tDiffuse, vUv); if (!(c.r >= 0.0 && c.r < 1e4)) c.r = 0.0; if (!(c.g >= 0.0 && c.g < 1e4)) c.g = 0.0; if (!(c.b >= 0.0 && c.b < 1e4)) c.b = 0.0; gl_FragColor = vec4(min(c.rgb, vec3(40.0)), 1.0); }',
        }),
      );
      c.addPass(new UnrealBloomPass(new T.Vector2(4, 4), 0.3, 0.75, 1.15));
      c.addPass(new OutputPass());
    }
    this.setBots(['#f2f0ea', '#5aa9e6']);
    this.compile(); // the ring and the robots, while the island is still on its way
    (window as unknown as { __arena?: Arena3D }).__arena = this; // for checking render cost from the console
  }
  private async compile() {
    const r = this.renderer,
      before = r.getRenderTarget(),
      // shaders differ between a picture for the screen and one that is worked on afterwards
      off = new T.WebGLRenderTarget(1, 1, { type: T.HalfFloatType });
    for (const target of this.composer ? [off] : [null, off]) {
      r.setRenderTarget(target);
      r.compile(this.scene, this.camera);
    }
    r.setRenderTarget(before);
    off.dispose();
    // the graphics card builds them on the side. its own compileAsync breaks if a robot is replaced
    // while it waits
    const since = performance.now();
    while (
      !this.disposed &&
      performance.now() - since < 10000 &&
      !r.info.programs!.every((p) => (p as unknown as { isReady(): boolean }).isReady())
    )
      await new Promise((go) => setTimeout(go, 15));
  }
  // everything has arrived: get it ready in the background, then show it all at once
  private async finish() {
    await this.compile();
    // the pictures go to the graphics card a few at a time
    const pictures = new Set<T.Texture>();
    this.scene.traverse((o) => {
      for (const m of [(o as T.Mesh).material ?? []].flat())
        for (const v of Object.values(m))
          if ((v as T.Texture | null)?.isTexture) pictures.add(v as T.Texture);
    });
    let since = performance.now();
    for (const p of pictures) {
      if (this.disposed) return;
      this.renderer.initTexture(p);
      if (performance.now() - since < 8) continue;
      await new Promise((go) => setTimeout(go));
      since = performance.now();
    }
    if (this.disposed) return;
    this.world.island.visible = true;
    if (!this.film) this.keepShadows();
    this.settle();
    this.ready = true;
  }
  // the island's shadows never change, so they are drawn once and kept. from then on every new shadow
  // picture starts as a copy of them, and only the robots and the rope are drawn into it
  private keepShadows() {
    const r = this.renderer,
      fixed: T.Object3D[] = [],
      visit = (o: T.Object3D) => {
        if (o.userData.moves || this.bots.some((b) => b.group === o)) return;
        if (o.castShadow && (o as T.Mesh).isMesh) fixed.push(o);
        o.children.forEach(visit);
      };
    visit(this.scene);
    const moving = [...this.bots.map((b) => b.group), this.rope] as T.Object3D[],
      shown = moving.map((o) => o.visible);
    moving.forEach((o) => (o.visible = false));
    r.shadowMap.needsUpdate = true;
    this.draw();
    moving.forEach((o, i) => (o.visible = shown[i]));
    const map = this.sun.shadow.map!,
      { width, height } = map,
      still = new T.WebGLRenderTarget(width, height, {
        depthTexture: new T.DepthTexture(width, height, T.UnsignedIntType),
      });
    r.initRenderTarget(still);
    r.copyTextureToTexture(map.depthTexture!, still.depthTexture!);
    for (const o of fixed) o.castShadow = false;
    this.still = still;
    const clear = r.clear.bind(r);
    r.clear = (...what) => {
      if (r.getRenderTarget() !== map) return clear(...what);
      r.copyTextureToTexture(still.depthTexture!, map.depthTexture!);
      r.setRenderTarget(map as T.WebGLRenderTarget);
    };
  }
  // stands in for the bloom: a glow around each lantern, and the haze when looking into the sunset
  private addGlow() {
    // finer than 8 bits, or the haze would show steps
    const n = 64,
      data = new Uint16Array(n * n * 4);
    for (let i = 0; i < n * n; i++) {
      const r = Math.min(1, Math.hypot((i % n) - 31.5, Math.floor(i / n) - 31.5) / 31),
        v = T.DataUtils.toHalfFloat((1 - r) ** 2 / (1 + 6 * r * r));
      data.set([v, v, v, 0x3c00], i * 4);
    }
    const map = new T.DataTexture(data, n, n, T.RGBAFormat, T.HalfFloatType),
      glow = (color: string, opacity: number, size: number, at: T.Vector3, over: boolean) => {
        const s = new T.Sprite(
          new T.SpriteMaterial({
            map,
            color: new T.Color(color).multiplyScalar(opacity),
            // lightens what is behind it, and never past white
            blending: T.CustomBlending,
            blendSrc: T.OneFactor,
            blendDst: T.OneMinusSrcColorFactor,
            depthWrite: false,
            depthTest: !over,
            fog: false,
            toneMapped: false,
          }),
        );
        s.material.premultipliedAlpha = true;
        s.position.copy(at);
        s.scale.setScalar(size);
        s.renderOrder = 3;
        s.layers.set(NEAR);
        this.scene.add(s);
        return s;
      };
    map.minFilter = map.magFilter = T.LinearFilter;
    map.needsUpdate = true;
    for (const [x, z] of LAMPS) glow('#ff9d4d', 0.75, 1.5, new T.Vector3(x, 0.95, z), false);
    // only as strong as the bright part of the sky is in the picture
    const haze = glow('#ffbfa6', 1, 200, new T.Vector3(...LIGHT.sky.glow).multiplyScalar(80), true),
      full = haze.material.color.clone(),
      at = new T.Vector3();
    this.haze = () => {
      this.camera.updateMatrixWorld();
      at.copy(haze.position).project(this.camera);
      const away = at.z > 1 ? 9 : Math.max(Math.abs(at.x) * 0.65, Math.abs(at.y)),
        k = 0.55 * T.MathUtils.smoothstep(1.5 - away, 0, 0.7);
      haze.visible = k > 0.01;
      haze.material.color.copy(full).multiplyScalar(k);
    };
  }
  // one robot alone on nothing, for the pictures of it (showcase/still.mjs)
  onlyBot() {
    this.scene.background = null;
    this.renderer.setClearAlpha(0);
    for (const o of this.scene.children)
      o.visible = o === this.bots[0].group || (o as T.Light).isLight === true;
  }
  turnBot(angle: number) {
    this.bots[0].group.position.set(0, 0, 0);
    this.bots[0].group.rotation.y = -angle;
  }
  hideRope() {
    this.rope.visible = false;
  }
  hideBots() {
    for (const b of this.bots) b.group.visible = b.blob.visible = false;
  }
  private makeBot(color: string): Bot3D {
    const g = new T.Group();
    const shell = new T.MeshPhysicalMaterial({
      color,
      roughness: 0.55,
      clearcoat: 0.25,
      clearcoatRoughness: 0.45,
      flatShading: true,
    });
    const steel = new T.MeshStandardMaterial({ color: '#d5dbe4', metalness: 1, roughness: 0.22 }),
      gun = new T.MeshStandardMaterial({ color: '#2a313b', metalness: 0.75, roughness: 0.4 }),
      rubber = new T.MeshStandardMaterial({
        color: '#14181d',
        roughness: 0.93,
        normalMap: this.world.bot.rubberNormal,
      });
    const core = new T.MeshStandardMaterial({
      color: '#ffffff',
      emissive: color,
      emissiveIntensity: 1.6,
      roughness: 0.2,
    });
    const lens = new T.MeshPhysicalMaterial({
      color: '#ffffff',
      emissive: '#dff1ff',
      emissiveIntensity: 0.6,
      roughness: 0.05,
      clearcoat: 1,
      side: T.DoubleSide,
    });
    const slit = new T.MeshStandardMaterial({
      color: '#000',
      emissive: '#9fb6c8',
      emissiveIntensity: 0.25,
      side: T.DoubleSide,
    });
    const dark = new T.MeshPhysicalMaterial({
      color: '#07090b',
      roughness: 0.18,
      clearcoat: 1,
      side: T.DoubleSide,
    });
    const add = (
      geo: T.BufferGeometry,
      mat: T.Material,
      x: number,
      y: number,
      z: number,
      parent: T.Object3D = g,
    ) => {
      const m = new T.Mesh(geo, mat);
      m.position.set(x, y, z);
      m.castShadow = true;
      m.receiveShadow = true;
      parent.add(m);
      return m;
    };
    const lathe = (pts: [number, number][], seg = 64) =>
      new T.LatheGeometry(
        pts.map(([r, y]) => new T.Vector2(r, y)),
        seg,
      );
    add(
      lathe([
        [0, 0.04],
        [0.38, 0.04],
        [0.425, 0.06],
        [0.43, 0.1],
        [0.41, 0.115],
        [0, 0.115],
      ]),
      gun,
      0,
      0,
      0,
    ); // chassis pan
    const SIDES = 16;
    // low, angular body: straight sides, a chamfered shoulder, a sloped front and a flat top
    const pts: [number, number][] = [
      [0.405, 0.11],
      [0.415, 0.15],
      [0.405, 0.19],
      [0.37, 0.212],
      [0.245, 0.325],
      [0.215, 0.34],
      [0, 0.34],
    ];
    add(lathe(pts, SIDES), shell, 0, 0, 0); // body shell, 16 flat sides
    add(new T.TorusGeometry(0.424, 0.02, 14, 72), rubber, 0, 0.1, 0).rotation.x = Math.PI / 2; // bumper
    add(
      lathe(
        [
          [0.389, 0.191],
          [0.399, 0.197],
          [0.387, 0.205],
        ],
        SIDES,
      ),
      steel,
      0,
      0,
      0,
    ); // trim ring
    add(new T.CylinderGeometry(0.2, 0.205, 0.014, SIDES), gun, 0, 0.345, 0); // top plate
    for (let k = 0; k < 8; k++) {
      const a = (k * Math.PI) / 4 + Math.PI / 8;
      add(
        new T.CylinderGeometry(0.009, 0.009, 0.008, 6),
        steel,
        Math.cos(a) * 0.18,
        0.353,
        Math.sin(a) * 0.18,
      );
    } // plate bolts
    const plough = add(
      new T.CylinderGeometry(0.47, 0.5, 0.15, 28, 1, true, Math.PI / 2 - 0.62, 1.24),
      new T.MeshStandardMaterial({
        color: '#d5dbe4',
        metalness: 1,
        roughness: 0.25,
        side: T.DoubleSide,
      }),
      0,
      0.1,
      0,
    );
    void plough; // curved plough
    for (const a of [-0.45, 0, 0.45])
      add(new T.SphereGeometry(0.013, 10, 8), gun, Math.cos(a) * 0.488, 0.12, -Math.sin(a) * 0.488); // plough rivets
    const band = (
      rTop: number,
      rBottom: number,
      h: number,
      y: number,
      arc: number,
      mat: T.Material,
    ) =>
      add(
        new T.CylinderGeometry(rTop, rBottom, h, 6, 1, true, Math.PI / 2 - arc / 2, arc),
        mat,
        0,
        y,
        0,
      );
    band(0.286, 0.339, 0.048, 0.268, (6 * Math.PI) / SIDES, dark); // sensor visor, across six sides
    band(0.313, 0.318, 0.004, 0.268, (6 * Math.PI) / SIDES, slit); // sensor slit
    const wheels: T.Object3D[] = [];
    for (const side of [1, -1]) {
      const w = new T.Group();
      const tyre = new T.Mesh(new T.TorusGeometry(0.092, 0.04, 16, 40), rubber);
      tyre.castShadow = true;
      w.add(tyre);
      for (let k = 0; k < 20; k++) {
        const a = (k * Math.PI) / 10;
        const tread = new T.Mesh(new T.CapsuleGeometry(0.009, 0.06, 4, 8), rubber);
        tread.rotation.x = Math.PI / 2;
        tread.position.set(Math.cos(a) * 0.132, Math.sin(a) * 0.132, 0);
        w.add(tread);
      }
      const hub = new T.Mesh(new T.CylinderGeometry(0.058, 0.058, 0.07, 28), steel);
      hub.rotation.x = Math.PI / 2;
      w.add(hub);
      const cap = new T.Mesh(new T.CylinderGeometry(0.03, 0.03, 0.02, 6), gun);
      cap.rotation.x = Math.PI / 2;
      cap.position.z = side * 0.034;
      w.add(cap);
      for (let k = 0; k < 5; k++) {
        const a = k * 1.2566;
        const bolt = new T.Mesh(new T.SphereGeometry(0.009, 8, 6), gun);
        bolt.position.set(Math.cos(a) * 0.042, Math.sin(a) * 0.042, side * 0.036);
        w.add(bolt);
      }
      w.position.set(0, 0.132, side * 0.4);
      g.add(w);
      wheels.push(w);
      const arch = add(new T.TorusGeometry(0.15, 0.022, 10, 24, Math.PI), gun, 0, 0.14, side * 0.4);
      void arch; // wheel arch
    }
    add(new T.CylinderGeometry(0.075, 0.08, 0.02, 32), steel, 0.02, 0.36, 0); // core mount
    add(new T.CylinderGeometry(0.058, 0.064, 0.014, 32), core, 0.02, 0.374, 0); // status light
    add(new T.CapsuleGeometry(0.045, 0.2, 6, 14), gun, -0.345, 0.2, 0).rotation.x = Math.PI / 2; // battery pack
    for (let k = 0; k < 6; k++)
      add(
        new T.CylinderGeometry(0.052, 0.052, 0.008, 20),
        steel,
        -0.345,
        0.2,
        (k - 2.5) * 0.04,
      ).rotation.x = Math.PI / 2; // cooling fins
    add(new T.CylinderGeometry(0.007, 0.01, 0.38, 10), gun, -0.19, 0.55, 0.13).rotation.z = 0.12;
    add(new T.SphereGeometry(0.014, 10, 8), steel, -0.168, 0.345, 0.13); // antenna
    add(new T.CylinderGeometry(0.012, 0.012, 0.03, 10), gun, -0.213, 0.74, 0.13).rotation.z = 0.12; // antenna tip
    const lidar = new T.Group();
    add(new T.CylinderGeometry(0.045, 0.052, 0.035, 28), gun, 0, 0, 0, lidar);
    add(new T.CylinderGeometry(0.046, 0.046, 0.01, 28), steel, 0, 0.022, 0, lidar);
    add(new T.SphereGeometry(0.012, 10, 8), lens, 0.044, 0.004, 0, lidar);
    lidar.position.set(-0.13, 0.37, -0.11);
    lidar.rotation.z = 0.2;
    g.add(lidar); // spinning scanner
    // a part sitting on one of the sloped sides, facing out at angle phi
    const SLOPE = Math.atan2(0.125, 0.113);
    const onSlope = (
      phi: number,
      geo: T.BufferGeometry,
      mat: T.Material,
      y = 0.27,
      lift = 0.004,
    ) => {
      const pivot = new T.Group();
      pivot.rotation.y = phi - Math.PI / 2;
      const r = (0.37 - ((y - 0.212) / 0.113) * 0.125) * Math.cos(Math.PI / SIDES) + lift;
      add(geo, mat, r, y, 0, pivot).rotation.z = SLOPE;
      g.add(pivot);
      return pivot;
    };
    const facet = (k: number) => ((k + 0.5) * Math.PI * 2) / SIDES;
    // bolts round the skirt, one per side
    for (let k = 0; k < SIDES; k++) {
      const a = facet(k),
        r = 0.408 * Math.cos(Math.PI / SIDES);
      const bolt = new T.CylinderGeometry(0.008, 0.008, 0.006, 6).rotateZ(-Math.PI / 2);
      add(bolt, steel, Math.sin(a) * r, 0.17, Math.cos(a) * r).rotation.y = a - Math.PI / 2;
    }
    // access panels on the rear quarters, with screws and status lights
    const led = new T.MeshStandardMaterial({
      color: '#111',
      emissive: color,
      emissiveIntensity: 1.4,
    });
    for (const k of [9, 14]) {
      onSlope(facet(k), new T.BoxGeometry(0.006, 0.07, 0.1), gun);
      for (const [dy, dz] of [
        [-0.027, -0.04],
        [-0.027, 0.04],
        [0.027, -0.04],
        [0.027, 0.04],
      ])
        onSlope(
          facet(k),
          new T.CylinderGeometry(0.004, 0.004, 0.004, 6).rotateZ(-Math.PI / 2),
          steel,
          0.27 + dy * 0.66,
          0.008,
        ).children[0].position.z = dz;
    }
    for (let i = 0; i < 3; i++)
      onSlope(facet(10), new T.BoxGeometry(0.004, 0.012, 0.012), led, 0.255 + i * 0.022, 0.003);
    // top plate: heat sink, two modules and a data port
    for (let i = 0; i < 7; i++)
      add(new T.BoxGeometry(0.07, 0.03, 0.004), steel, -0.1, 0.367, -0.06 + i * 0.02);
    add(new T.BoxGeometry(0.075, 0.006, 0.13), gun, -0.1, 0.353, 0); // heat sink base
    add(new T.BoxGeometry(0.05, 0.016, 0.04), dark, 0.11, 0.36, 0.09); // module
    add(new T.BoxGeometry(0.035, 0.012, 0.05), gun, 0.1, 0.358, -0.1); // module
    add(new T.BoxGeometry(0.022, 0.008, 0.012), steel, 0.13, 0.37, -0.1); // data port
    // cables from the battery up to the plate
    for (const z of [0.05, -0.05]) {
      const path = new T.CatmullRomCurve3([
        new T.Vector3(-0.36, 0.25, z),
        new T.Vector3(-0.3, 0.31, z),
        new T.Vector3(-0.2, 0.36, z * 0.8),
        new T.Vector3(-0.14, 0.362, z * 0.6),
      ]);
      add(new T.TubeGeometry(path, 16, 0.007, 6), rubber, 0, 0, 0);
    }
    // scanner: a bright segment in the visor that turns toward the opponent
    const scan = new T.Group(),
      beam = new T.MeshStandardMaterial({
        color: '#000',
        emissive: color,
        emissiveIntensity: 5,
        side: T.DoubleSide,
      });
    add(
      new T.CylinderGeometry(0.316, 0.322, 0.012, 4, 1, true, Math.PI / 2 - 0.11, 0.22),
      beam,
      0,
      0.268,
      0,
      scan,
    );
    g.add(scan);
    for (const part of [...wheels, lidar, scan]) part.userData.moves = true;
    for (const part of [g, ...wheels, lidar, scan]) fuse(part);
    const blob = new T.Mesh(
      new T.PlaneGeometry(1.6, 1.6),
      new T.MeshBasicMaterial({ map: this.blobTex, transparent: true, depthWrite: false }),
    );
    blob.rotation.x = -Math.PI / 2;
    blob.position.y = 0.009;
    this.scene.add(blob);
    this.scene.add(g);
    return {
      group: g,
      wheels,
      lidar,
      core,
      scan,
      blob,
      spin: [0, 0],
      paint: [shell.color, core.emissive, led.emissive, beam.emissive],
    };
  }
  setBots(colors: string[]) {
    if (colors.length === this.bots.length) {
      // same robots in other colours
      colors.forEach((color, i) => {
        for (const c of this.bots[i].paint) c.set(color);
        (this.trails[i].line.material as T.LineBasicMaterial).color.set(color);
      });
      this.resetTrails();
      return;
    }
    const old = [...this.bots.flatMap((b) => [b.group, b.blob]), ...this.trails.map((t) => t.line)];
    for (const o of old) {
      this.scene.remove(o);
      // off the graphics card too (their pictures are shared, so those stay)
      o.traverse((x) => {
        const m = x as T.Mesh;
        m.geometry?.dispose();
        for (const mat of [m.material ?? []].flat()) mat.dispose();
      });
    }
    this.bots = [];
    this.trails = [];
    colors.forEach((color) => {
      this.bots.push(this.makeBot(color));
      const pts = new Float32Array(200 * 3);
      const geo = new T.BufferGeometry();
      geo.setAttribute('position', new T.BufferAttribute(pts, 3));
      geo.setDrawRange(0, 0);
      const line = new T.Line(
        geo,
        new T.LineBasicMaterial({ color, transparent: true, opacity: 0.45 }),
      );
      line.frustumCulled = false;
      this.scene.add(line);
      this.trails.push({ line, pts, n: 0 });
    });
  }
  resetTrails() {
    this.marked = -1;
    for (const t of this.trails) {
      t.n = 0;
      t.line.geometry.setDrawRange(0, 0);
    }
  }
  resetPoses() {
    for (const b of this.bots) {
      b.group.position.y = 0;
      b.group.rotation.z = 0;
    }
  }
  botPosition(i: number) {
    return this.bots[i]?.group.position ?? new T.Vector3();
  }
  // focus picks whose sensor lines are drawn
  // dt is 0 while the match is paused
  sync(sim: Simulation, dt: number, focus = 0) {
    this.clock += dt;
    const mark = sim.tick % 3 === 0 && sim.tick !== this.marked,
      drive = sim.done ? 0 : dt * 14; // wheels stop with the match
    if (mark) this.marked = sim.tick;
    if (sim.radius !== this.lastRadius) {
      this.lastRadius = sim.radius;
      const s = sim.radius / RING;
      this.rope.scale.set(s, s, 1);
      this.outZone.geometry.dispose();
      this.outZone.geometry = new T.RingGeometry(sim.radius, RING, 96);
    }
    sim.bots.forEach((b, i) => {
      const bot = this.bots[i];
      if (!bot) return;
      const g = bot.group;
      g.position.x = b.x;
      g.position.z = b.y;
      g.rotation.y = -b.angle;
      if (b.alive) g.position.y = 0;
      else {
        g.position.y = Math.max(-2.6, g.position.y - dt * 3.2);
        g.rotation.z += dt * 2.2;
      }
      // wheels turn with motor power, the core glows with effort
      bot.spin[0] += b.action[0] * drive;
      bot.spin[1] += b.action[1] * drive;
      bot.wheels[0].rotation.z = -bot.spin[0];
      bot.wheels[1].rotation.z = -bot.spin[1];
      bot.core.emissiveIntensity =
        0.9 + (1.5 * (Math.abs(b.action[0]) + Math.abs(b.action[1]))) / 2;
      bot.lidar.rotation.y += dt * 5;
      // the visor scanner follows the nearest opponent, within the visor's width
      let near: (typeof sim.bots)[number] | null = null,
        best = Infinity;
      for (const o of sim.bots)
        if (o !== b && o.alive) {
          const d2 = (o.x - b.x) ** 2 + (o.y - b.y) ** 2;
          if (d2 < best) {
            best = d2;
            near = o;
          }
        }
      if (near) {
        let rel = Math.atan2(near.y - b.y, near.x - b.x) - b.angle;
        rel = Math.atan2(Math.sin(rel), Math.cos(rel));
        const max = (3 * Math.PI) / 16 - 0.12,
          want = -Math.max(-max, Math.min(max, rel));
        bot.scan.rotation.y += (want - bot.scan.rotation.y) * Math.min(1, dt * 12);
      }
      bot.blob.position.x = b.x;
      bot.blob.position.z = b.y;
      bot.blob.visible = b.alive;
      const t = this.trails[i];
      if (b.alive && mark && this.showTrails) {
        if (t.n === 200) {
          t.pts.copyWithin(0, 3);
          t.n--;
        }
        t.pts.set([b.x, 0.014, b.y], t.n * 3);
        t.n++;
        t.line.geometry.attributes.position.needsUpdate = true;
        t.line.geometry.setDrawRange(0, t.n);
      }
      t.line.visible = this.showTrails;
    });
    const a = sim.bots[focus],
      o = this.showSensors && a?.alive ? sim.nearest(a) : undefined; // the one its sensors read
    this.sensors.visible = !!o;
    if (o) {
      (this.toOpp.geometry as T.BufferGeometry).setFromPoints([
        new T.Vector3(a.x, 0.5, a.y),
        new T.Vector3(o.x, 0.5, o.y),
      ]);
      (this.toCentre.geometry as T.BufferGeometry).setFromPoints([
        new T.Vector3(a.x, 0.5, a.y),
        new T.Vector3(0, 0.5, 0),
      ]);
    }
  }
  // fixed pixel budget per frame, the browser scales it up to fill the canvas
  resize() {
    const w = this.canvas.clientWidth,
      h = this.canvas.clientHeight;
    if (!w || !h) return;
    const pr = this.film
      ? this.film.pixelRatio
      : Math.min(window.devicePixelRatio, 2, Math.sqrt((this.budget * this.quality) / (w * h)));
    if (w === this.sizedW && h === this.sizedH && pr === this.sizedPr) return; // the canvas may be reused, so check this view's own size
    this.sizedW = w;
    this.sizedH = h;
    this.sizedPr = pr;
    this.renderer.setPixelRatio(pr);
    this.renderer.setSize(w, h, false);
    this.composer?.setPixelRatio(pr);
    this.composer?.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }
  // ms per frame on the GPU, over n frames
  benchmark(n = 20) {
    const gl = this.renderer.getContext(),
      px = new Uint8Array(4),
      wait = () => gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
    this.draw();
    wait();
    const t = performance.now();
    for (let i = 0; i < n; i++) this.draw();
    wait();
    return (performance.now() - t) / n;
  }
  // before the first picture is shown: draw a few unseen, and fewer pixels if they take long
  private settle() {
    if (this.film || !this.canvas.clientWidth) return;
    this.resize();
    for (let i = 0; i < 4; i++) {
      const ms = this.benchmark(2);
      if (ms < 13) return;
      if (!this.lighten(13 / ms)) {
        if (ms > (this.opts.light ? 80 : 24)) this.onSlow?.();
        return;
      }
      this.resize();
    }
  }
  // draw a smaller share of the pixels. false if it is already the smallest
  private lighten(k: number) {
    const least = this.opts.light ? 0.3 : 0.6; // the light view looks better than fewer than that
    if (this.quality <= least) return false;
    this.set(Math.max(least, this.quality * Math.max(0.5, Math.min(0.8, k))));
    return true;
  }
  private set(quality: number) {
    this.quality = quality;
    this.world.thin(quality < 0.6 ? 0.6 : 1);
  }
  // every second or so: draw fewer pixels below about 50 fps, and give up on this level of detail if
  // even the fewest are too many
  private govern(ms: number, now: number) {
    if (this.film || !this.ready || capped || ms > 1000) return;
    if (!this.times.length) this.since = now;
    this.times.push(ms);
    if (this.times.length < 60 && (now - this.since < 2500 || this.times.length < 8)) return;
    const usual = this.times.sort((a, b) => a - b)[this.times.length >> 1];
    this.times = [];
    if (usual < 21) {
      // it may only have been busy for a moment: if there is time to spare, step back up
      if (this.quality < 1 && ++this.calm >= 3 && this.raised < 4 && this.benchmark(3) < 7) {
        this.set(Math.min(1, this.quality / 0.75));
        this.raised++;
        this.calm = 0;
      }
      return;
    }
    this.calm = 0;
    // the drawing itself is quick, so the browser runs at 30 fps (phones do, to save power)
    if (usual < 40 && this.benchmark(3) < 12) {
      capped = true;
      return;
    }
    if (!this.lighten(17 / usual) && usual > (this.opts.light ? 90 : 26)) this.onSlow?.();
  }
  render() {
    const now = performance.now(),
      ms = now - (this.lastRender || now);
    this.lastRender = now;
    this.govern(ms, now);
    if (this.disposed) return; // govern may have switched to another view
    this.resize();
    this.world.tick(this.film ? this.film.step : Math.min(0.1, ms / 1000), !!this.film); // fixed step when filming
    this.renderer.shadowMap.needsUpdate = !!this.film || (this.frame2++ & 1) === 0; // shadows every second frame
    this.draw();
  }
  private draw() {
    if (this.bokeh) (this.bokeh.uniforms as any).focus.value = this.focus;
    this.haze?.();
    if (this.composer) this.composer.render();
    else this.renderer.render(this.scene, this.camera);
  }
  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this.world.dispose();
    this.composer?.dispose();
    this.still?.dispose();
    this.scene.environment?.dispose();
    // three.js shares one lookup texture between all renderers, and its list of users would keep
    // this one, and the page it was on, in memory
    this.scene.traverse((o) => {
      for (const m of [(o as T.Mesh).material ?? []].flat())
        (
          this.renderer.properties.get(m) as { uniforms?: { dfgLUT?: T.IUniform } }
        )?.uniforms?.dfgLUT?.value?.dispose();
    });
    const w = window as unknown as { __arena?: Arena3D };
    if (w.__arena === this) delete w.__arena;
    // free the GPU now: browsers only allow a few live WebGL views, phones even fewer
    this.renderer.dispose();
    this.renderer.forceContextLoss();
  }
}
