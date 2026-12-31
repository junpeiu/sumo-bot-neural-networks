// the island: 3D scans and photo textures from Poly Haven (polyhaven.com), CC0, made lighter ahead of
// time by showcase/island.mjs and showcase/light.mjs. the files are in showcase/data/world/
import * as T from 'three';
import { Water } from 'three/examples/jsm/objects/Water.js';
import { request } from '../data';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import { textures, fbm } from './textures';
import { SUN, LIGHT, dome } from './lighting';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';

const BASE = './world/';
// how much is loaded and drawn. light: smaller pictures, for phones and slower computers.
// film: every triangle of the scans, for rendering the films
export type Detail = 'light' | 'full' | 'film';
// things only the camera sees are on this layer, and the sea's mirror leaves them out
export const NEAR = 1;
// the island is cut like a cake, so the slices behind the camera are not drawn
const SLICES = 6;

const pose = (
  x: number,
  y: number,
  z: number,
  s: number | [number, number, number],
  rx = 0,
  ry = 0,
  rz = 0,
) =>
  new T.Matrix4().compose(
    new T.Vector3(x, y, z),
    new T.Quaternion().setFromEuler(new T.Euler(rx, ry, rz)),
    typeof s === 'number' ? new T.Vector3(s, s, s) : new T.Vector3(...s),
  );

// grass blades, each a bent sliver with its own tint, in one mesh per slice of the island
function makeLawn(ground: number, count: number) {
  // three triangles: two for the lower half, one for the tip
  const blade = new T.BufferGeometry(),
    at: number[] = [],
    tint: number[] = [],
    up: number[] = [];
  for (const [x, y] of [
    [-1, 0],
    [1, 0],
    [-0.55, 0.5],
    [0.55, 0.5],
    [0, 1],
  ]) {
    at.push(x * 0.0175, y, y * y * 0.32);
    up.push(0, 0.86, 0.5);
    tint.push(...Array(3).fill(0.35 + y * 0.65));
  }
  blade.setAttribute('position', new T.Float32BufferAttribute(at, 3));
  blade.setAttribute('normal', new T.Float32BufferAttribute(up, 3));
  blade.setAttribute('color', new T.Float32BufferAttribute(tint, 3));
  blade.setIndex([0, 1, 2, 2, 1, 3, 2, 3, 4]);
  const look = new T.MeshStandardMaterial({
      side: T.DoubleSide,
      roughness: 0.82,
      vertexColors: true,
      name: 'lawn', // the names are for showcase/pathtrace/
    }),
    slices: { m: T.Matrix4; c: T.Color }[][] = Array.from({ length: SLICES }, () => []),
    q = new T.Quaternion(),
    axis = new T.Vector3(0, 1, 0);
  let s = 1;
  const rnd = () => {
    s = (Math.imul(s, 1664525) + 1013904223) | 0;
    return (s >>> 0) / 4294967296;
  };
  for (let i = 0; i < count; i++) {
    let x = 0,
      z = 0;
    do {
      const a = rnd() * Math.PI * 2,
        r = Math.sqrt(6.0 * 6.0 + rnd() * (7.78 * 7.78 - 6.0 * 6.0));
      x = Math.cos(a) * r;
      z = Math.sin(a) * r;
    } while (z > 5.9 && x > 1.5 && x < 3.3);
    const patch = fbm((x + 9) / 18, (z + 9) / 18, 7, 163, 3),
      h = 0.09 + rnd() * 0.13 + patch * 0.08;
    q.setFromAxisAngle(axis, rnd() * Math.PI * 2);
    slices[slice(x, z)].push({
      m: new T.Matrix4().compose(
        new T.Vector3(x, ground + 0.005, z),
        q,
        new T.Vector3(1 + rnd() * 0.6, h, 1),
      ),
      c: new T.Color().setHSL(
        0.24 + rnd() * 0.07 + patch * 0.04,
        0.38 + rnd() * 0.2,
        0.2 + rnd() * 0.12 + patch * 0.08,
      ),
    });
  }
  return slices.map((list) => {
    const lawn = new T.InstancedMesh(blade, look, list.length);
    list.forEach(({ m, c }, i) => {
      lawn.setMatrixAt(i, m);
      lawn.setColorAt(i, c);
    });
    lawn.receiveShadow = true;
    lawn.layers.set(NEAR);
    return lawn;
  });
}
const slice = (x: number, z: number) =>
  Math.min(SLICES - 1, Math.floor((Math.atan2(z, x) / (Math.PI * 2) + 0.5) * SLICES));

export function buildPhotoWorld(
  rng: () => number,
  lamps: readonly (readonly [number, number])[],
  detail: Detail,
  onReady: () => void,
) {
  // hidden until all of it is here
  const island = new T.Group();
  island.visible = false;
  let alive = true,
    needles = 1;
  const manager = new T.LoadingManager(() => {
    if (!alive) return;
    Object.assign(mat, matMaps);
    // a picture that did not arrive would paint its surface black or turn it into a mirror
    for (const m of [mat, ...looks])
      for (const k of ['map', 'normalMap', 'roughnessMap', 'aoMap'] as const)
        if (m[k] && !m[k].image) m[k] = null;
    mat.needsUpdate = true;
    if (!skyMap.image) sky.visible = false;
    onReady();
  });
  // decode pictures off the main thread, so the page doesn't freeze while they load.
  // same pixels as a TextureLoader: flipped, no premultiply, no colour conversion
  const bitmaps = new T.ImageBitmapLoader(manager).setOptions({
    imageOrientation: 'flipY',
    premultiplyAlpha: 'none',
  });
  // Safari before 17 gets these options wrong, so it uses the plain loader (as GLTFLoader does)
  const ua = navigator.userAgent,
    oldSafari =
      /^((?!chrome|android).)*safari/i.test(ua) && +(ua.match(/Version\/(\d+)/)?.[1] ?? 0) < 17,
    plain = new T.TextureLoader(manager);
  // some pictures are used twice with different tiling: fetch each file once
  const waiting = new Map<string, T.Texture[]>();
  const picture = (url: string) => {
    if (oldSafari || typeof createImageBitmap === 'undefined') return plain.load(url);
    const t = new T.Texture();
    t.flipY = false;
    const list = waiting.get(url);
    if (list) list.push(t);
    else {
      waiting.set(url, [t]);
      const arrived = (img: ImageBitmap) => {
        const all = waiting.get(url)!;
        all[0].image = img;
        for (const x of all) {
          x.source = all[0].source;
          x.needsUpdate = true;
        }
      };
      // asked for again once, as a phone's connection can drop for a moment
      bitmaps.load(url, arrived, undefined, () => bitmaps.load(url, arrived));
    }
    return t;
  };
  const tex = (name: string, srgb: boolean, rx: number, ry = rx) => {
    const t = picture(`${BASE}${detail === 'light' ? 'tex-small' : 'tex'}/${name}.webp`);
    t.wrapS = t.wrapT = T.RepeatWrapping;
    t.repeat.set(rx, ry);
    t.anisotropy = detail === 'light' ? 4 : 8;
    if (srgb) t.colorSpace = T.SRGBColorSpace;
    return t;
  };
  // colour, normal, roughness and AO maps
  const looks: T.MeshStandardMaterial[] = [];
  const surface = (name: string, rx: number, ry = rx, o: T.MeshStandardMaterialParameters = {}) => {
    const arm = tex(`${name}_arm`, false, rx, ry),
      m = new T.MeshStandardMaterial({
        map: tex(`${name}_diff`, true, rx, ry),
        normalMap: tex(`${name}_nor`, false, rx, ry),
        roughnessMap: arm,
        aoMap: arm,
        roughness: 1,
        ...o,
      });
    looks.push(m);
    return m;
  };
  const add = (
    geo: T.BufferGeometry,
    mat: T.Material | T.Material[],
    x = 0,
    y = 0,
    z = 0,
    cast = true,
  ) => {
    const m = new T.Mesh(geo, mat);
    m.position.set(x, y, z);
    m.castShadow = cast;
    m.receiveShadow = true;
    island.add(m);
    return m;
  };
  const ground = -0.36;

  // sky, and the reflections of the finished island
  const skyMap = picture(`${BASE}sky.webp`),
    sky = dome(skyMap);
  skyMap.colorSpace = T.SRGBColorSpace;
  skyMap.wrapS = T.RepeatWrapping;
  skyMap.generateMipmaps = false;
  skyMap.minFilter = T.LinearFilter;
  sky.userData.sky = true;
  island.add(sky);
  const light = picture(`${BASE}light.webp`);
  light.generateMipmaps = false;
  light.minFilter = light.magFilter = T.NearestFilter;

  // sea
  const ripples = picture(`${BASE}tex/waternormals.webp`);
  ripples.wrapS = ripples.wrapT = T.RepeatWrapping;
  const sea = new Water(new T.PlaneGeometry(420, 420), {
    textureWidth: detail === 'light' ? 256 : 512,
    textureHeight: detail === 'light' ? 256 : 512,
    waterNormals: ripples,
    sunDirection: SUN.clone(),
    sunColor: 0x2a2024,
    waterColor: 0x06121c,
    distortionScale: 0.6,
    fog: true,
  });
  sea.rotation.x = -Math.PI / 2;
  sea.position.y = -1.9;
  (sea.material as T.ShaderMaterial).uniforms.size.value = 5;
  let skip = false,
    primed = false;
  const mirror = sea.onBeforeRender;
  sea.onBeforeRender = function (this: Water, r, s, c, g, m, grp) {
    const target = r.getRenderTarget(),
      face = r.getActiveCubeFace(),
      probe = !!(target?.texture as T.CubeTexture | undefined)?.isCubeTexture;
    if ((s as T.Scene).overrideMaterial || (skip && primed && !probe)) return;
    primed = true;
    mirror.call(this, r, s, c, g, m, grp);
    // the mirror forgets which side of a cube was being drawn, and the rest would land on the first
    if (probe) r.setRenderTarget(target, face);
  }; // skip the mirror in depth passes, redraw it every second frame
  island.add(sea);

  // island: rock cliff, stony beach, grass on top
  const cliff = new T.CylinderGeometry(7.75, 6.6, 1.9, 160, 20, true);
  const cp = cliff.attributes.position as T.BufferAttribute;
  for (let i = 0; i < cp.count; i++) {
    const x = cp.getX(i),
      y = cp.getY(i),
      z = cp.getZ(i),
      t = (y + 0.95) / 1.9,
      a = Math.atan2(z, x) / (Math.PI * 2) + 0.5;
    const k =
      1 +
      ((fbm(a, t * 0.5, 10, 131, 6) - 0.5) * 1.3 * (1 - t * t * t) + (1 - t) * (1 - t) * 0.55) /
        Math.hypot(x, z);
    cp.setX(i, x * k);
    cp.setZ(i, z * k);
  }
  cliff.computeVertexNormals();
  const cn = cliff.attributes.normal as T.BufferAttribute;
  for (let row = 0; row < 21; row++) {
    const a = row * 161,
      b = a + 160;
    const nx = cn.getX(a) + cn.getX(b),
      ny = cn.getY(a) + cn.getY(b),
      nz = cn.getZ(a) + cn.getZ(b),
      l = Math.hypot(nx, ny, nz);
    cn.setXYZ(a, nx / l, ny / l, nz / l);
    cn.setXYZ(b, nx / l, ny / l, nz / l);
  }
  add(cliff, surface('rock_face_03', 20, 1, { normalScale: new T.Vector2(1.6, 1.6) }), 0, -1.3, 0);
  add(
    new T.CylinderGeometry(7.0, 9.8, 0.95, 96, 3, true),
    surface('coast_sand_rocks_02', 12, 1),
    0,
    -2.0,
    0,
    false,
  );
  const soil = new T.MeshStandardMaterial({ color: '#2b241b', roughness: 1 });
  add(
    new T.CylinderGeometry(7.86, 7.74, 0.3, 120),
    [soil, surface('leafy_grass', 5, 5, { color: '#b9c6a4' }), soil],
    0,
    -0.5,
    0,
  );
  island.add(...makeLawn(ground, 16000));

  // ring base: dark concrete, pale slab on top, steel trim
  const stone = (name: string, tint: string) => [
    surface(name, 22, 0.25, { color: tint }),
    surface(name, 4, 4, { color: tint }),
    surface(name, 22, 0.25, { color: tint }),
  ];
  add(
    new T.CylinderGeometry(5.9, 6.02, 0.3, 128),
    stone('concrete_floor_worn_001', '#8b8f96'),
    0,
    -0.22,
    0,
  );
  add(
    new T.CylinderGeometry(5.68, 5.72, 0.14, 128),
    stone('brushed_concrete', '#e2e4e6'),
    0,
    -0.071,
    0,
  );
  add(
    new T.TorusGeometry(5.7, 0.012, 8, 200),
    new T.MeshStandardMaterial({ color: '#d5dbe4', metalness: 1, roughness: 0.25 }),
    0,
    -0.002,
    0,
    false,
  ).rotation.x = Math.PI / 2;

  // jetty
  const post = surface('weathered_planks', 0.3, 1.4, { color: '#8a7d6c' });
  const planks: T.BufferGeometry[] = [];
  for (let i = 0; i < 11; i++) {
    const g = new T.BoxGeometry(1.6, 0.07, 0.225),
      uv = g.attributes.uv as T.BufferAttribute;
    for (let k = 0; k < uv.count; k++) uv.setY(k, uv.getY(k) + ((i * 0.37) % 1) / 0.16);
    g.rotateY((((i * 3) % 5) - 2) * 0.006);
    g.translate(2.4 + (((i * 7) % 5) - 2) * 0.012, -0.6, 6.2 + i * 0.26);
    planks.push(g);
  }
  add(mergeGeometries(planks), surface('weathered_planks', 1, 0.16));
  for (const x of [1.68, 3.12])
    for (const z of [6.3, 8.6]) add(new T.CylinderGeometry(0.075, 0.09, 1.5, 16), post, x, -1.2, z);
  for (const [x, z] of lamps)
    add(new T.CylinderGeometry(0.05, 0.065, 1.0, 16), post, x, ground + 0.5, z); // lantern posts

  // where the scans go (seeded, same every time)
  const trees: { x: number; z: number; s: number; i: number }[] = [];
  for (let i = 0; i < 24; i++) {
    const a = rng() * Math.PI * 2,
      rad = 6.2 + rng() * 1.0,
      x = Math.cos(a) * rad,
      z = Math.sin(a) * rad,
      s = 0.7 + rng() * 0.6;
    if (z > 3.2 && Math.abs(x) < 3.6) continue;
    trees.push({ x, z, s, i });
  }
  const rocks: { x: number; y: number; z: number; r: number; rot: [number, number, number] }[] = [];
  for (let i = 0; i < 30; i++) {
    const a = rng() * Math.PI * 2,
      rad = 6.1 + rng() * 2.3,
      r = 0.2 + rng() * 0.42;
    rocks.push({
      x: Math.cos(a) * rad,
      y: rad > 7.7 ? -1.6 : -0.3,
      z: Math.sin(a) * rad,
      r,
      rot: [rng(), rng(), rng()],
    });
  }
  let seed = 0; // set again for each scan, so the island is always the same
  const rnd = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) | 0;
    return (seed >>> 0) / 4294967296;
  };
  const scan = (name: string, o: T.MeshStandardMaterialParameters = {}) =>
    surface(name, 1, 1, { name, side: T.DoubleSide, aoMap: null, ...o });
  const SCANS: Record<string, T.MeshStandardMaterial> = {
    // the trees have their colours in the model
    fir: new T.MeshPhysicalMaterial({
      name: 'fir',
      vertexColors: true,
      side: T.DoubleSide,
      roughness: 0.5,
      specularColor: new T.Color(0.053, 0.053, 0.053),
    }),
    rock_moss_set_01: scan('rock_moss_set_01'),
    rock_07: scan('rock_07', { vertexColors: true }),
    rock_face_01: scan('rock_face_01'),
    fern_02: scan('fern_02', { alphaTest: 0.5 }),
    Lantern_01: scan('Lantern_01', {
      metalness: 1,
      roughness: 0.05,
      transparent: true,
      opacity: 0.22,
      depthWrite: false,
    }),
  };
  SCANS.Lantern_01.metalnessMap = SCANS.Lantern_01.roughnessMap;
  const gltf = new GLTFLoader(manager);
  gltf.setMeshoptDecoder(MeshoptDecoder);
  const model = `island${detail === 'film' ? '-film' : ''}.glb`;
  const build = ({ scene: root }: { scene: T.Group }) => {
    if (!alive) return;
    root.updateMatrixWorld(true);
    const kinds = new Map<string, T.Mesh[]>();
    root.traverse((o) => {
      const m = o as T.Mesh;
      if (!m.isMesh) return;
      const name = m.userData.name.split('/')[0];
      kinds.set(name, [...(kinds.get(name) ?? []), m]);
    });
    // draw one scan at many places, one mesh for each slice of the island
    const place = (m: T.Mesh, look: T.Material, at: T.Matrix4[], near = false) => {
      const slices: T.Matrix4[][] = Array.from({ length: SLICES }, () => []);
      for (const p of at) slices[slice(p.elements[12], p.elements[14])].push(p);
      for (const list of slices) {
        if (!list.length) continue;
        const mesh = new T.InstancedMesh(m.geometry, look, list.length);
        list.forEach((p, i) => mesh.setMatrixAt(i, p.clone().multiply(m.matrixWorld)));
        mesh.castShadow = !near;
        mesh.receiveShadow = true;
        if (near) mesh.layers.set(NEAR);
        if (look === SCANS.fir && detail !== 'film') {
          // the needles are in a random order, so the first part of them is a thinner tree
          const all = m.geometry.index!.count;
          mesh.onBeforeRender = (_r, _s, camera) =>
            m.geometry.setDrawRange(
              0,
              Math.floor((all * (camera.layers.isEnabled(NEAR) ? needles : 0.35)) / 3) * 3,
            );
        }
        island.add(mesh);
      }
    };
    const each = (
      name: string,
      start: number,
      then: (m: T.Mesh, k: number, of: number) => void,
    ) => {
      seed = start;
      const list = kinds.get(name) ?? [];
      list.forEach((m, k) => then(m, k, list.length));
    };
    each('fir', 0, (m, k, of) =>
      place(
        m,
        SCANS.fir,
        trees
          .filter((t) => t.i % of === k)
          .map((t) => pose(t.x, ground - 0.02, t.z, 2.9 * t.s, 0, t.i * 2.4, 0)),
      ),
    );
    const scatter = (name: string, start: number, offset: number) =>
      each(name, start, (m, k, of) => {
        const at: T.Matrix4[] = [];
        rocks.forEach((r, i) => {
          if ((i + offset) % 3 === 0 && Math.floor(i / 3) % of === k)
            at.push(
              pose(
                r.x,
                r.y,
                r.z,
                [r.r * 2.6, r.r * 1.9, r.r * 2.2],
                r.rot[0] * 0.5,
                r.rot[1] * 6,
                r.rot[2] * 0.5,
              ),
            );
        });
        for (let j = 0; j < 4; j++) {
          const a = rnd() * Math.PI * 2,
            rad = 7.5 + rnd() * 0.9,
            s = 1.1 + rnd() * 1.5;
          at.push(
            pose(
              Math.cos(a) * rad,
              -1.75 + rnd() * 0.25,
              Math.sin(a) * rad,
              [s * 1.2, s * 0.8, s],
              rnd() * 0.4,
              rnd() * 6.3,
              rnd() * 0.4,
            ),
          );
        } // big boulders where the cliff meets the sea
        place(m, SCANS[name], at);
      });
    scatter('rock_moss_set_01', 0x1f123bb5, 0);
    scatter('rock_07', 0x5a7c9d31, 1);
    scatter('rock_face_01', 0x2ec41a07, 2);
    each('fern_02', 0x73b1e6cd, (m) => {
      const at: T.Matrix4[] = [];
      for (let j = 0; j < 16; j++) {
        const a = rnd() * Math.PI * 2,
          rad = 6.15 + rnd() * 1.5,
          x = Math.cos(a) * rad,
          z = Math.sin(a) * rad;
        if (z > 5.9 && x > 1.4 && x < 3.4) continue;
        at.push(pose(x, ground, z, 0.28 + rnd() * 0.3, 0, rnd() * 6.3, 0));
      }
      place(m, SCANS.fern_02, at, true);
    });
    each('Lantern_01', 0, (m) =>
      place(
        m,
        SCANS.Lantern_01,
        lamps.map(([x, z]) => pose(x, ground + 1.0, z, 2.1, 0, Math.atan2(x, z), 0)),
      ),
    );
  };
  manager.itemStart(model);
  request(BASE.slice(2) + model)
    .then((r) => r.arrayBuffer())
    .then((bytes) => gltf.parseAsync(bytes, BASE))
    .then(build)
    .catch((err) => console.error('The island goes without its trees and rocks.', err))
    .finally(() => manager.itemEnd(model));
  // not lit by anything: the lantern's own light is inside it, and dividing by that distance fails
  const flame = new T.MeshBasicMaterial({ name: 'flame', color: '#ffdca8' });
  for (const [x, z] of lamps)
    add(new T.SphereGeometry(0.03, 16, 12), flame, x, ground + 1.27, z, false).scale.y = 1.6;

  // the grain is added once it has loaded: until then the mat would shine like a mirror
  const mat = new T.MeshStandardMaterial({ color: '#27303c', roughness: 0.92 });
  const matMaps = {
    normalMap: tex('rubberized_track_nor', false, 7),
    normalScale: new T.Vector2(0.55, 0.55),
    roughnessMap: tex('rubberized_track_arm', false, 7),
  };
  const tx = textures();
  const ropeMap = (t: T.Texture) => {
    const c = t.clone();
    c.repeat.set(90, 1);
    c.needsUpdate = true;
    return c;
  };
  return {
    island,
    light,
    // ring mat: dark rubber with a fine pebbled grain
    mat: mat as T.Material,
    rope: new T.MeshStandardMaterial({
      color: '#e6dcc4',
      map: ropeMap(tx.ropeAO),
      normalMap: ropeMap(tx.ropeN),
      normalScale: new T.Vector2(1.3, 1.3),
      roughness: 0.9,
    }) as T.Material,
    // tyre rubber
    bot: { rubberNormal: tex('rubberized_track_nor', false, 3, 1) },
    tick(dt: number, everyFrame = false) {
      skip = everyFrame ? false : !skip;
      (sea.material as T.ShaderMaterial).uniforms.time.value += dt * 0.5;
    },
    // share of the needles the camera sees; the sea's mirror always gets by with a third
    thin(share: number) {
      needles = share;
    },
    dispose() {
      alive = false;
    },
  };
}
