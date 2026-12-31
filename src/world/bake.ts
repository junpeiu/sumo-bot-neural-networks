// works out the light of the island once, from the original sky photo and the finished scene.
// only used on this computer, by showcase/light.mjs. visitors get the results as files
import * as T from 'three';
import { FullScreenQuad } from 'three/examples/jsm/postprocessing/Pass.js';
import skyFile from '../../../island/sky.hdr?url';
import type { Arena3D } from './arena3d';
import { SUN } from './lighting';

const DUSK = 0.3, // the photo is from just after sunset, shown darker so the lanterns stand out
  LOW = 0.06, // the sky picture goes this far below the horizon (radians)
  SIZE = 128; // pixels along one side of the reflection cube
const NO_NAN = `if (!(c.r >= 0.0 && c.r < 1e4)) c.r = 0.0; if (!(c.g >= 0.0 && c.g < 1e4)) c.g = 0.0; if (!(c.b >= 0.0 && c.b < 1e4)) c.b = 0.0;`;

// reads the sky photo (run-length encoded RGBE) into half floats, the same numbers as three's
// HDRLoader. every brightness is looked up in a table of all 65,536 byte and exponent pairs
function readSky(file: Uint8Array) {
  let pos = 0;
  const line = () => {
    const from = pos;
    while (file[pos] !== 10) pos++;
    return String.fromCharCode(...file.subarray(from, pos++));
  };
  while (line() !== '');
  const [, h, w] = line()
    .match(/-Y (\d+) \+X (\d+)/)!
    .map(Number);
  const half = new Uint16Array(65536),
    f = new Float32Array(1),
    u = new Uint32Array(f.buffer);
  for (let e = 0; e < 256; e++)
    for (let m = 0; m < 256; m++) {
      f[0] = Math.min(m * (Math.pow(2, e - 128) / 255), 65504);
      const x = (u[0] >> 23) & 255,
        frac = u[0] & 0x7fffff,
        k = x - 127;
      half[(e << 8) | m] =
        k < -27
          ? 0
          : k < -14
            ? (0x0400 >> (-k - 14)) + (frac >> (-k - 1))
            : ((k + 15) << 10) + (frac >> 13);
    }
  const row = new Uint8Array(4 * w),
    out = new Uint16Array(4 * w * h);
  for (let y = 0, o = 0; y < h; y++) {
    pos += 4;
    for (let p = 0; p < 4 * w;) {
      const n = file[pos++];
      if (n > 128) {
        row.fill(file[pos++], p, p + n - 128);
        p += n - 128;
      } else for (const end = p + n; p < end;) row[p++] = file[pos++];
    }
    for (let i = 0; i < w; i++, o += 4) {
      const e = row[i + 3 * w] << 8;
      out[o] = half[e | row[i]];
      out[o + 1] = half[e | row[i + w]];
      out[o + 2] = half[e | row[i + 2 * w]];
      out[o + 3] = 0x3c00;
    }
  }
  return { width: w, height: h, data: out };
}

// a cube of pictures from one point, drawn through a second cube without broken pixels, as the blur
// would spread them into every reflection
function around(r: T.WebGLRenderer, scene: T.Scene, size: number, y: number) {
  const make = () => new T.WebGLCubeRenderTarget(size, { type: T.HalfFloatType }),
    raw = make(),
    probe = new T.CubeCamera(0.1, 200, raw);
  probe.position.set(0, y, 0);
  probe.children.forEach((c) => c.layers.enable(1));
  probe.update(r, scene);
  const clean = make(),
    stage = new T.Scene();
  stage.add(
    new T.Mesh(
      new T.BoxGeometry(2, 2, 2),
      new T.ShaderMaterial({
        side: T.BackSide,
        uniforms: { map: { value: raw.texture } },
        vertexShader:
          'varying vec3 vDir; void main(){ vDir = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
        fragmentShader: `uniform samplerCube map; varying vec3 vDir; void main(){ vec3 c = textureCube(map, vDir).rgb; ${NO_NAN} gl_FragColor = vec4(min(c, vec3(60.0)), 1.0); }`,
      }),
    ),
  );
  new T.CubeCamera(0.1, 10, clean).update(r, stage);
  raw.dispose();
  return clean;
}
const numbers = (r: T.WebGLRenderer, t: T.WebGLRenderTarget) => {
  const half = new Uint16Array(t.width * t.height * 4);
  r.readRenderTargetPixels(t, 0, 0, t.width, t.height, half);
  return Float32Array.from(half, T.DataUtils.fromHalfFloat);
};
// 0..1 values, first row at the bottom as the graphics card has them, to a webp picture
function picture(values: Float32Array, width: number, height: number, quality: number) {
  const c = document.createElement('canvas'),
    img = new ImageData(width, height);
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++)
      for (let k = 0; k < 4; k++)
        img.data[(y * width + x) * 4 + k] =
          k === 3
            ? 255
            : Math.round(
                Math.min(1, Math.max(0, values[((height - 1 - y) * width + x) * 4 + k])) * 255,
              );
  c.width = width;
  c.height = height;
  c.getContext('2d')!.putImageData(img, 0, 0);
  return c.toDataURL('image/webp', quality).split(',')[1];
}
const srgb = (v: number) => (v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055);

export async function bake(arena: Arena3D) {
  const r = arena.renderer,
    scene = arena.scene,
    file = readSky(new Uint8Array(await (await fetch(skyFile)).arrayBuffer())),
    photo = new T.DataTexture(file.data, file.width, file.height, T.RGBAFormat, T.HalfFloatType);
  photo.minFilter = photo.magFilter = T.LinearFilter;
  photo.colorSpace = T.LinearSRGBColorSpace;
  photo.flipY = true;
  photo.needsUpdate = true;
  photo.mapping = T.EquirectangularReflectionMapping;
  const turn = Math.atan2(SUN.z, SUN.x); // line up the bright part of the sky with the sun
  // the fog has the average colour of the horizon, so far water fades out
  const fog = [0, 0, 0];
  let n = 0;
  for (let y = Math.floor(file.height * 0.485); y < Math.floor(file.height * 0.5); y++)
    for (let x = 0; x < file.width; x += 8, n++)
      for (let k = 0; k < 3; k++)
        fog[k] += T.DataUtils.fromHalfFloat(file.data[(y * file.width + x) * 4 + k]);
  fog.forEach((v, k) => (fog[k] = +((v / n) * DUSK).toFixed(5)));

  // the sky alone, unrolled into a wide picture
  const alone = new T.Scene();
  alone.background = photo;
  alone.backgroundIntensity = DUSK;
  alone.backgroundRotation.y = turn;
  const cube = around(r, alone, 1024, 0),
    wide = new T.WebGLRenderTarget(1024, 256, { type: T.HalfFloatType }),
    quad = new FullScreenQuad(
      new T.ShaderMaterial({
        uniforms: { map: { value: cube.texture } },
        vertexShader:
          'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
        fragmentShader: `uniform samplerCube map; varying vec2 vUv; void main(){
          float a = (vUv.x - 0.5) * 6.28318530718, b = ${(-LOW).toFixed(4)} + vUv.y * ${(Math.PI / 2 + LOW).toFixed(6)};
          vec3 d = vec3(cos(a) * cos(b), sin(b), sin(a) * cos(b)); gl_FragColor = vec4(textureCube(map, d).rgb, 1.0); }`,
      }),
    );
  r.setRenderTarget(wide);
  quad.render(r);
  r.setRenderTarget(null);
  const sky = numbers(r, wide);
  let top = 0;
  for (let i = 0; i < sky.length; i++) if (i % 4 < 3) top = Math.max(top, sky[i]);
  // the middle of the part that is bright enough to glow, as a direction
  const glow = new T.Vector3();
  for (let y = 0; y < 256; y++)
    for (let x = 0; x < 1024; x++) {
      const i = (y * 1024 + x) * 4,
        bright = Math.max(0, (sky[i] + sky[i + 1] + sky[i + 2]) / 3 - 1.15),
        a = (x / 1024 - 0.5) * Math.PI * 2,
        b = -LOW + (y / 256) * (Math.PI / 2 + LOW);
      glow.x += Math.cos(a) * Math.cos(b) ** 2 * bright;
      glow.y += Math.sin(b) * Math.cos(b) * bright;
      glow.z += Math.sin(a) * Math.cos(b) ** 2 * bright;
    }
  glow.normalize();

  // the finished scene from the middle of the ring, lit by that sky, without the robots
  scene.background = photo;
  scene.backgroundIntensity = DUSK;
  scene.backgroundRotation.y = turn;
  const pmrem = new T.PMREMGenerator(r);
  scene.environment = pmrem.fromEquirectangular(photo).texture;
  scene.environmentRotation.y = turn;
  scene.environmentIntensity = 0.45;
  (scene.fog as T.Fog).color.setRGB(fog[0], fog[1], fog[2]);
  scene.traverse((o) => {
    if (o.userData.sky) o.visible = false;
  });
  arena.hideBots();
  r.shadowMap.needsUpdate = true;
  const env = pmrem.fromCubemap(around(r, scene, SIZE, 0.55).texture),
    light = numbers(r, env);
  let lo = Infinity,
    hi = 0,
    sum = 0;
  for (let i = 0; i < light.length; i++)
    if (i % 4 < 3) {
      hi = Math.max(hi, light[i]);
      if (light[i] > 0) lo = Math.min(lo, light[i]);
      sum += light[i];
    }
  const from = Math.max(-9, Math.log2(lo)),
    stops = Math.log2(hi) - from;
  return {
    sky: picture(
      sky.map((v) => srgb(v / top)),
      1024,
      256,
      1,
    ),
    light: picture(
      light.map((v) => (Math.log2(Math.max(v, 1e-6)) - from) / stops),
      env.width,
      env.height,
      1,
    ),
    made: {
      fog,
      sky: { top: +top.toFixed(4), low: LOW, glow: glow.toArray().map((v) => +v.toFixed(3)) },
      env: {
        width: env.width,
        height: env.height,
        from: +from.toFixed(4),
        stops: +stops.toFixed(4),
        grey: +(sum / (light.length * 0.75)).toFixed(4),
      },
    },
  };
}
