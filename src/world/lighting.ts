// the light of the island. it never changes, so it is worked out once by showcase/light.mjs and
// stored: light.webp holds the reflections and the soft light, sky.webp the sky, light.json the rest
import * as T from 'three';
import { FullScreenQuad } from 'three/examples/jsm/postprocessing/Pass.js';
import made from './light.json';

// low evening sun
export const SUN = new T.Vector3(8, 5.6, 5).normalize();
export const LIGHT = made as {
  fog: [number, number, number];
  // brightest value, how far below the horizon it goes, and where it glows
  sky: { top: number; low: number; glow: [number, number, number] };
  env: { width: number; height: number; from: number; stops: number; grey: number };
};

// the reflections, as three.js wants them. plain grey until the picture is here, so every shader
// can be built before that and stays the same after
export function reflections(renderer: T.WebGLRenderer) {
  const { width, height, from, stops, grey } = LIGHT.env;
  const target = new T.WebGLRenderTarget(width, height, {
    type: T.HalfFloatType,
    depthBuffer: false,
    generateMipmaps: false,
    magFilter: T.LinearFilter,
    minFilter: T.LinearFilter,
    colorSpace: T.LinearSRGBColorSpace,
  });
  target.texture.mapping = T.CubeUVReflectionMapping;
  const draw = (map: T.Texture | null) => {
    const quad = new FullScreenQuad(
        new T.ShaderMaterial({
          uniforms: { map: { value: map }, grey: { value: map ? 0 : grey } },
          vertexShader:
            'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
          fragmentShader: `uniform sampler2D map; uniform float grey; varying vec2 vUv;
            void main(){ vec3 c = exp2(texture2D(map, vUv).rgb * ${stops.toFixed(4)} + ${from.toFixed(4)});
              gl_FragColor = vec4(grey > 0.0 ? vec3(grey) : c, 1.0); }`,
          depthTest: false,
          depthWrite: false,
        }),
      ),
      before = renderer.getRenderTarget();
    renderer.setRenderTarget(target);
    quad.render(renderer);
    renderer.setRenderTarget(before);
    (quad.material as T.Material).dispose();
    quad.dispose();
  };
  draw(null);
  return { target, draw };
}

// the sky, as a dome that stays around whichever camera looks at it
export function dome(map: T.Texture) {
  const { top, low } = LIGHT.sky,
    across = 64,
    up = 16,
    R = 100,
    geo = new T.PlaneGeometry(1, 1, across, up),
    p = geo.attributes.position as T.BufferAttribute,
    uv = geo.attributes.uv as T.BufferAttribute;
  for (let i = 0; i < p.count; i++) {
    const a = (uv.getX(i) - 0.5) * Math.PI * 2,
      b = -low + uv.getY(i) * (Math.PI / 2 + low);
    p.setXYZ(i, Math.cos(a) * Math.cos(b) * R, Math.sin(b) * R, Math.sin(a) * Math.cos(b) * R);
  }
  const sky = new T.Mesh(
    geo,
    new T.MeshBasicMaterial({
      name: 'sky',
      map,
      fog: false,
      side: T.DoubleSide,
      depthWrite: false,
    }),
  );
  sky.material.color.setScalar(top);
  // as far away as anything can be, or it would cut into the sea
  sky.material.onBeforeCompile = (s) =>
    (s.vertexShader = s.vertexShader.replace(
      '#include <project_vertex>',
      '#include <project_vertex>\ngl_Position.z = gl_Position.w;',
    ));
  sky.frustumCulled = false;
  sky.renderOrder = 1; // after everything solid, so only the visible part is drawn
  sky.onBeforeRender = (_r, _s, camera) => sky.matrixWorld.copyPosition(camera.matrixWorld);
  return sky;
}
