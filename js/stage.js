// Draws everything: the camera picture, the mesh laid over it, and the items standing in the room.

import * as THREE from 'three';

const { DataUtils } = THREE;
const FAR = 60;

// ---- shader pieces -----------------------------------------------------------------------------------

// Real things in front of an item hide it. Two depth pictures are compared: the room mesh (steady) and
// the latest depth map (catches a hand or a person). Edges are dithered over a few centimetres.
const HIDE = `
uniform sampler2D uRoom; uniform sampler2D uLive; uniform vec2 uScreen; uniform float uHide;
float hiddenBy(float depth) {
  vec2 at = gl_FragCoord.xy / uScreen;
  float room = texture2D(uRoom, at).r;
  float live = texture2D(uLive, at).r;
  float give = 0.045 + 0.022 * depth;
  float soft = 0.02 + 0.012 * depth;
  float behindRoom = smoothstep(give - soft, give + soft, depth - room);
  float moving = step(live, room - 0.16 - 0.05 * room);
  float behindLive = smoothstep(give * 1.6 - soft, give * 1.6 + soft, depth - live) * moving;
  return max(behindRoom, behindLive) * uHide;
}
float grain() { return fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))); }
`;

const ROOM_VERTEX = `
in vec4 color; in float born;
uniform float uTime; uniform float uFall;
out vec3 vN; out vec3 vC; out vec2 vU; out vec3 vW; out float vAge; out float vDepth;
void main() {
  int k = gl_VertexID & 3;
  vU = vec2(k == 1 || k == 2 ? 1.0 : 0.0, k >= 2 ? 1.0 : 0.0);
  vN = normal; vC = color.rgb;
  vAge = uTime - born;
  // New cloth settles onto the surface from just above it.
  float t = clamp(vAge / 0.7, 0.0, 1.0);
  float lift = (1.0 - t) * (1.0 - t) * uFall;
  vec3 p = position + vec3(0.0, 0.16, 0.0) * lift + normal * 0.03 * lift;
  vW = p;
  vec4 m = modelViewMatrix * vec4(p, 1.0);
  vDepth = -m.z;
  gl_Position = projectionMatrix * m;
}`;

export class Stage {
  constructor(canvas) {
    this.canvas = canvas;
    const r = new THREE.WebGLRenderer({ canvas, antialias: true, stencil: true, alpha: false, powerPreference: 'high-performance' });
    r.autoClear = false;
    r.toneMapping = THREE.NeutralToneMapping;
    r.setClearColor(0x000000, 1);
    this.renderer = r;
    this.camera = new THREE.PerspectiveCamera(50, 1, 0.05, FAR);
    this.camera.matrixAutoUpdate = false;
    this.view = 'camera';
    this.time = 0;
    this.lens = { f: 300, w: 360, h: 480 };
    this.crop = { w: 960, h: 1280 };
    this.picture = { w: 960, h: 1280 };
    this.dim = { now: 0, want: 0 };
    this.lights = [];
    this.chunks = new Map();

    // depth pictures for hiding items behind real things
    const target = () => new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, format: THREE.RGBAFormat, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: false });
    this.roomDepth = target();
    this.liveDepth = target();
    this.hide = { uRoom: { value: this.roomDepth.texture }, uLive: { value: this.liveDepth.texture }, uScreen: { value: new THREE.Vector2(1, 1) }, uHide: { value: 1 } };

    this.#buildBackdrop();
    this.#buildPaper();
    this.#buildRoom();
    this.#buildLive();
    this.#buildItems();
    this.resize();
  }

  // ---- the camera picture -------------------------------------------------------------------------------

  #buildBackdrop() {
    const blank = document.createElement('canvas');
    blank.width = blank.height = 2;
    this.video = new THREE.Texture(blank);
    this.video.minFilter = this.video.magFilter = THREE.LinearFilter;
    this.video.generateMipmaps = false;
    this.video.needsUpdate = true;
    this.backdrop = new THREE.Scene();
    this.backdropMaterial = new THREE.ShaderMaterial({
      depthTest: false, depthWrite: false,
      uniforms: { map: { value: this.video }, uSpan: { value: new THREE.Vector2(1, 1) }, uDim: { value: 0 }, uFade: { value: 0 } },
      vertexShader: 'uniform vec2 uSpan; varying vec2 vU; void main() { vU = 0.5 + (uv - 0.5) * uSpan; gl_Position = vec4(position.xy, 1.0, 1.0); }',
      fragmentShader: `uniform sampler2D map; uniform float uDim; uniform float uFade; varying vec2 vU;
        void main() { vec3 c = texture2D(map, vU).rgb; float g = dot(c, vec3(0.3, 0.59, 0.11));
          c = mix(c, vec3(g) * vec3(0.72, 0.8, 1.0) * 0.26, uDim);        // lights off: darker and bluer
          c = mix(c, mix(vec3(g), vec3(1.0), 0.08) * 0.72, uFade);         // quieter behind the mesh
          gl_FragColor = vec4(c, 1.0); }`,
    });
    const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.backdropMaterial);
    quad.frustumCulled = false;
    this.backdrop.add(quad);
  }

  /** The model view stands on the same dot-and-cross paper as the start screen. */
  #buildPaper() {
    this.paper = new THREE.Scene();
    const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({
      depthTest: false, depthWrite: false, uniforms: { uCell: { value: 34 } },
      vertexShader: 'void main() { gl_Position = vec4(position.xy, 1.0, 1.0); }',
      fragmentShader: `uniform float uCell;
        void main() { vec2 p = mod(gl_FragCoord.xy, uCell) - uCell * 0.5; vec2 q = abs(p); float u = uCell / 34.0;
          float cross = (1.0 - smoothstep(0.5 * u - 0.5, 0.5 * u + 0.5, min(q.x, q.y))) * step(max(q.x, q.y), 3.2 * u);
          vec2 e = abs(q - uCell * 0.5); float dot = 1.0 - smoothstep(0.8 * u, 1.5 * u, length(e));
          gl_FragColor = vec4(mix(vec3(1.0), vec3(0.137, 0.259, 0.847), 0.3 * max(cross, dot)), 1.0); }`,
    }));
    quad.frustumCulled = false;
    this.paper.add(quad);
  }

  setVideo(video) {
    this.video.dispose();
    this.video = new THREE.Texture(video);
    this.video.isVideoTexture = true;                           // upload as is, without colour conversion
    this.video.update = () => {};                               // we say when
    this.video.minFilter = this.video.magFilter = THREE.LinearFilter;
    this.video.generateMipmaps = false;
    this.video.colorSpace = THREE.NoColorSpace;
    this.backdropMaterial.uniforms.map.value = this.video;
    this.roomMaterials.glow.uniforms.map.value = this.video;
  }

  /** Copy the current video frame to the GPU now, so the picture and the pose belong together. */
  uploadVideo() {
    this.video.needsUpdate = true;
    this.renderer.initTexture(this.video);
  }

  /** @param f focal length in pixels of a w x h crop out of a picture of the given size */
  setLens(f, w, h, crop, picture) {
    this.lens = { f, w, h };
    if (crop) this.crop = crop;
    if (picture) this.picture = picture;
    this.#project();
  }

  #project() {
    const { width: W, height: H } = this;
    const { w: pw, h: ph } = this.picture;
    // The picture covers the screen; whatever sticks out is cut off evenly.
    const s = Math.max(W / pw, H / ph);
    this.backdropMaterial.uniforms.uSpan.value.set(W / (pw * s), H / (ph * s));
    this.roomMaterials.glow.uniforms.uSpan.value.copy(this.backdropMaterial.uniforms.uSpan.value);
    const f = this.lens.f * (this.crop.w / this.lens.w) * s;     // focal length in screen pixels
    this.focal = f;
    this.camera.fov = (2 * Math.atan(H / 2 / f) * 180) / Math.PI;
    this.camera.aspect = W / H;
    this.camera.updateProjectionMatrix();
  }

  resize(quality = this.quality ?? 1) {
    this.quality = quality;
    const { clientWidth: W, clientHeight: H } = this.canvas;
    this.width = Math.max(1, W);
    this.height = Math.max(1, H);
    const ratio = Math.min(globalThis.devicePixelRatio || 1, 2) * quality;
    this.renderer.setPixelRatio(ratio);
    this.renderer.setSize(this.width, this.height, false);
    const dw = Math.round((this.width * ratio) / 3);
    const dh = Math.round((this.height * ratio) / 3);
    this.roomMaterials.net.uniforms.uWidth.value = 0.65 * ratio;           // the same thread at every sharpness
    this.roomMaterials.model.uniforms.uWidth.value = 0.4 * ratio;
    this.paper.children[0].material.uniforms.uCell.value = 34 * ratio;
    this.roomDepth.setSize(dw, dh);
    this.liveDepth.setSize(dw, dh);
    this.hide.uScreen.value.set(Math.floor(this.width * ratio), Math.floor(this.height * ratio));
    this.#project();
  }

  /** World-to-camera pose with x right, y down, z forward. */
  setPose({ R, t }) {
    const m = this.camera.matrixWorld;
    const c = [0, 1, 2].map((i) => -(R[i] * t[0] + R[3 + i] * t[1] + R[6 + i] * t[2]));
    m.set(R[0], -R[3], -R[6], c[0], R[1], -R[4], -R[7], c[1], R[2], -R[5], -R[8], c[2], 0, 0, 0, 1);
    this.camera.matrix.copy(m);
    this.camera.matrixWorldInverse.copy(m).invert();
    this.camera.position.set(...c);
    this.camera.quaternion.setFromRotationMatrix(m);
  }

  // ---- the room mesh ------------------------------------------------------------------------------------------

  #buildRoom() {
    this.room = new THREE.Scene();
    this.room.matrixWorldAutoUpdate = false;
    const common = { glslVersion: THREE.GLSL3, side: THREE.DoubleSide, vertexShader: ROOM_VERTEX };
    const uniforms = (extra) => ({ uTime: { value: 0 }, uFall: { value: 0 }, ...extra });
    const wire = `
      float net(vec2 u, float w) { vec2 e = min(u, 1.0 - u) / fwidth(u); return 1.0 - smoothstep(w - 0.6, w + 0.6, min(e.x, e.y)); }`;
    this.roomMaterials = {
      // how far away the real surface is
      depth: new THREE.ShaderMaterial({ ...common, uniforms: uniforms(), fragmentShader: 'in float vDepth; out vec4 o; void main() { o = vec4(vDepth, 0.0, 0.0, 1.0); }' }),
      // nothing to see, but later passes only touch the nearest surface
      block: new THREE.ShaderMaterial({ ...common, uniforms: uniforms(), colorWrite: false, polygonOffset: true, polygonOffsetFactor: 1.5, polygonOffsetUnits: 2, fragmentShader: 'out vec4 o; void main() { o = vec4(0.0); }' }),
      // the net: thread coloured by what it lies on
      net: new THREE.ShaderMaterial({
        ...common, transparent: true, depthWrite: false,
        uniforms: uniforms({ uWidth: { value: 1.3 }, uFloor: { value: -10 }, uEye: { value: new THREE.Vector3() } }),
        fragmentShader: `
          in vec3 vN; in vec2 vU; in vec3 vW; in float vAge; in float vDepth; out vec4 o;
          uniform float uWidth; uniform float uFloor; ${wire}
          void main() {
            vec3 n = normalize(vN);
            float level = smoothstep(0.75, 0.93, n.y);
            float upright = 1.0 - smoothstep(0.25, 0.5, abs(n.y));
            vec3 yellow = vec3(1.0, 0.79, 0.16), white = vec3(1.0), red = vec3(1.0, 0.27, 0.36), blue = vec3(0.32, 0.47, 1.0);
            // floors yellow, walls white, tops of things red, everything round or sloping blue
            float raised = level * smoothstep(0.12, 0.28, vW.y - uFloor);
            vec3 c = mix(mix(blue, white, upright), mix(yellow, red, raised), level);
            float line = net(vU, uWidth);
            float fresh = exp(-max(vAge, 0.0) * 2.6);
            float far = 1.0 - smoothstep(3.0, 7.0, vDepth);
            float a = max(line * 0.92, 0.13) * mix(0.35, 1.0, far);
            c = mix(c, vec3(1.0), fresh * 0.8);
            a = max(a, fresh * 0.55);
            o = vec4(c, a * smoothstep(0.0, 0.12, vAge + 0.04));
          }`,
      }),
      // light from placed lamps, falling on the real surfaces in the picture
      glow: new THREE.ShaderMaterial({
        ...common, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
        stencilWrite: true, stencilRef: 255, stencilZPass: THREE.ReplaceStencilOp,
        uniforms: uniforms({ map: { value: null }, uSpan: { value: new THREE.Vector2(1, 1) }, uScreen: this.hide.uScreen, uCount: { value: 0 }, uAt: { value: Array.from({ length: 4 }, () => new THREE.Vector4()) }, uTint: { value: Array.from({ length: 4 }, () => new THREE.Color()) } }),
        fragmentShader: `
          in vec3 vN; in vec3 vW; out vec4 o;
          uniform sampler2D map; uniform vec2 uSpan; uniform vec2 uScreen; uniform int uCount; uniform vec4 uAt[4]; uniform vec3 uTint[4];
          void main() {
            vec3 c = texture(map, 0.5 + (gl_FragCoord.xy / uScreen - 0.5) * uSpan).rgb;
            vec3 n = normalize(vN), sum = vec3(0.0);
            for (int i = 0; i < 4; i++) { if (i >= uCount) break;
              vec3 d = uAt[i].xyz - vW; float q = dot(d, d);
              sum += uTint[i] * uAt[i].w * (0.25 + 0.75 * max(0.0, dot(n, d / sqrt(q)))) / (0.12 + q); }
            o = vec4((c * 0.85 + 0.05) * sum, 1.0);
          }`,
      }),
      // the scan itself, for walking around it from outside
      model: new THREE.ShaderMaterial({
        ...common, uniforms: uniforms({ uWidth: { value: 0.8 } }),
        fragmentShader: `
          in vec3 vN; in vec3 vC; in vec2 vU; in float vDepth; out vec4 o; uniform float uWidth; ${wire}
          void main() { vec3 n = normalize(vN); if (!gl_FrontFacing) discard;
            float l = 0.78 + 0.3 * dot(n, normalize(vec3(0.35, 0.85, 0.4)));
            vec3 c = pow(vC, vec3(0.92)) * l;
            float far = 1.0 - smoothstep(4.0, 10.0, vDepth);
            o = vec4(mix(c, vec3(0.14, 0.26, 0.85), net(vU, uWidth) * 0.3 * far), 1.0); }`,
      }),
    };
    const quads = 12000;
    const index = new Uint16Array(quads * 6);
    for (let i = 0; i < quads; i++) index.set([i * 4, i * 4 + 1, i * 4 + 2, i * 4, i * 4 + 2, i * 4 + 3], i * 6);
    this.quadIndex = new THREE.BufferAttribute(index, 1);
  }

  updateChunks(chunks) {
    for (const c of chunks) {
      let m = this.chunks.get(c.key);
      if (m) m.geometry.dispose();
      if (!c.quads) { if (m) { this.room.remove(m); this.chunks.delete(c.key); } continue; }
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(c.position, 3));
      g.setAttribute('normal', new THREE.BufferAttribute(c.normal, 4, true));
      g.setAttribute('color', new THREE.BufferAttribute(c.color, 4, true));
      g.setAttribute('born', new THREE.BufferAttribute(c.born, 1));
      g.setIndex(this.quadIndex);
      g.setDrawRange(0, Math.min(c.quads, 12000) * 6);
      g.boundingSphere = new THREE.Sphere(new THREE.Vector3(...c.center), 0.95);
      if (!m) {
        m = new THREE.Mesh(g, this.roomMaterials.net);
        m.matrixAutoUpdate = false;
        this.room.add(m);
        this.chunks.set(c.key, m);
      } else m.geometry = g;
    }
  }

  clearRoom() {
    for (const m of this.chunks.values()) { m.geometry.dispose(); this.room.remove(m); }
    this.chunks.clear();
  }

  // ---- the latest depth map, as a surface hanging in front of where it was taken ------------------------------------

  #buildLive() {
    this.live = new THREE.Scene();
    this.liveTexture = null;
    const uniforms = { map: { value: null }, uMap: { value: new THREE.Vector2(0.15, 0.3) }, uRay: { value: new THREE.Vector4() }, uTexel: { value: new THREE.Vector2() }, uPose: { value: new THREE.Matrix4() }, uRange: { value: new THREE.Vector2(0.4, 4) }, uLift: { value: 1 } };
    const vertexShader = `
      in vec2 cell; uniform sampler2D map; uniform vec2 uMap; uniform vec4 uRay; uniform vec2 uTexel; uniform mat4 uPose;
      out float vInv; out float vEdge; out float vDepth; out vec2 vU; out vec3 vW;
      float inv(vec2 u) { return max(0.03, uMap.x * texture(map, u).r + uMap.y); }
      void main() {
        vU = cell; float q = inv(cell); vInv = q;
        float l = inv(cell - vec2(uTexel.x, 0.0)), r = inv(cell + vec2(uTexel.x, 0.0)), t = inv(cell - vec2(0.0, uTexel.y)), b = inv(cell + vec2(0.0, uTexel.y));
        vEdge = max(max(abs(l - q), abs(r - q)), max(abs(t - q), abs(b - q))) / q;
        vec3 p = vec3((cell - 0.5) * uRay.xy, 1.0) / q;                      // camera axes: y down, z forward
        vec4 world = uPose * vec4(p, 1.0);
        vW = world.xyz;
        vec4 m = viewMatrix * world;
        vDepth = -m.z; gl_Position = projectionMatrix * m;
      }`;
    const common = { glslVersion: THREE.GLSL3, side: THREE.DoubleSide, uniforms, vertexShader };
    this.liveMaterials = {
      depth: new THREE.ShaderMaterial({ ...common, fragmentShader: 'in float vDepth; in float vEdge; out vec4 o; void main() { if (vEdge > 0.3) discard; o = vec4(vDepth, 0.0, 0.0, 1.0); }' }),
      // a relief map: colour by distance, a thin line every quarter metre, a bold one every metre
      relief: new THREE.ShaderMaterial({ ...common, depthTest: false, depthWrite: false, fragmentShader: `
        in float vInv; in vec2 vU; out vec4 o; uniform vec2 uRange; uniform sampler2D map; uniform vec2 uMap; uniform vec2 uTexel;
        vec3 ramp(float t) {
          vec3 a = vec3(1.0, 0.93, 0.62), b = vec3(0.98, 0.74, 0.13), c = vec3(0.92, 0.22, 0.3), d = vec3(0.55, 0.2, 0.66), e = vec3(0.14, 0.26, 0.86), f = vec3(0.05, 0.08, 0.27);
          return t < 0.14 ? mix(a, b, t / 0.14) : t < 0.38 ? mix(b, c, (t - 0.14) / 0.24) : t < 0.58 ? mix(c, d, (t - 0.38) / 0.2) : t < 0.8 ? mix(d, e, (t - 0.58) / 0.22) : mix(e, f, (t - 0.8) / 0.2); }
        float line(float v, float w) { float f = abs(fract(v - 0.5) - 0.5) / max(fwidth(v), 1e-4); return 1.0 - smoothstep(w - 0.5, w + 0.7, f); }
        void main() {
          float q = max(0.03, uMap.x * texture(map, vU).r + uMap.y);
          float z = 1.0 / q;
          float t = clamp((1.0 / uRange.x - q) / (1.0 / uRange.x - 1.0 / uRange.y), 0.0, 1.0);
          vec3 c = ramp(t);
          float l = texture(map, vU + vec2(-uTexel.x, -uTexel.y)).r - texture(map, vU + vec2(uTexel.x, uTexel.y)).r;
          c *= clamp(1.0 + l * uMap.x / q * 2.2, 0.72, 1.28);                  // light from the upper left
          float fine = smoothstep(6.0, 2.5, z);
          c = mix(c, vec3(1.0), line(z * 4.0, 0.5) * 0.32 * fine);
          c = mix(c, vec3(1.0), line(z, 1.0) * 0.8);
          o = vec4(c, 1.0); }` }),
    };
    // lamplight again, for the parts of the picture that have no mesh yet
    const { map: uVideo, ...shine } = this.roomMaterials.glow.uniforms;
    this.liveMaterials.glow = new THREE.ShaderMaterial({
      ...common, uniforms: { ...uniforms, ...shine, uVideo }, transparent: true, blending: THREE.AdditiveBlending,
      stencilWrite: true, stencilRef: 255, stencilFunc: THREE.NotEqualStencilFunc,
      fragmentShader: `
        in vec3 vW; in float vEdge; out vec4 o;
        uniform sampler2D uVideo; uniform vec2 uSpan; uniform vec2 uScreen; uniform int uCount; uniform vec4 uAt[4]; uniform vec3 uTint[4];
        void main() {
          if (vEdge > 0.3) discard;
          vec3 c = texture(uVideo, 0.5 + (gl_FragCoord.xy / uScreen - 0.5) * uSpan).rgb, sum = vec3(0.0);
          for (int i = 0; i < 4; i++) { if (i >= uCount) break; vec3 d = uAt[i].xyz - vW; sum += uTint[i] * uAt[i].w * 0.62 / (0.12 + dot(d, d)); }
          o = vec4((c * 0.85 + 0.05) * sum, 1.0);
        }`,
    });
    this.liveMesh = new THREE.Mesh(new THREE.BufferGeometry(), this.liveMaterials.depth);
    this.liveMesh.frustumCulled = false;
    this.live.add(this.liveMesh);
  }

  /** @param d { value, w, h, a, b, R, t, f, trackW, trackH } */
  setDepth(d) {
    const { w, h } = d;
    if (!this.liveTexture || this.liveTexture.image.width !== w || this.liveTexture.image.height !== h) {
      this.liveTexture?.dispose();
      this.liveTexture = new THREE.DataTexture(new Uint16Array(w * h), w, h, THREE.RedFormat, THREE.HalfFloatType);
      this.liveTexture.minFilter = this.liveTexture.magFilter = THREE.LinearFilter;
      const gw = Math.round(w / 2);
      const gh = Math.round(h / 2);
      const cell = new Float32Array((gw + 1) * (gh + 1) * 2);
      const idx = [];
      for (let y = 0, i = 0; y <= gh; y++) for (let x = 0; x <= gw; x++) {
        cell[i++] = x / gw; cell[i++] = y / gh;
        if (x < gw && y < gh) { const o = y * (gw + 1) + x; idx.push(o, o + 1, o + gw + 1, o + 1, o + gw + 2, o + gw + 1); }
      }
      const g = new THREE.BufferGeometry();
      g.setAttribute('cell', new THREE.BufferAttribute(cell, 2));
      g.setIndex(idx);
      this.liveMesh.geometry.dispose();
      this.liveMesh.geometry = g;
    }
    const px = this.liveTexture.image.data;
    for (let i = 0; i < px.length; i++) px[i] = DataUtils.toHalfFloat(d.value[i]);
    this.liveTexture.needsUpdate = true;
    const u = this.liveMaterials.depth.uniforms;
    u.map.value = this.liveTexture;
    u.uMap.value.set(d.a, d.b);
    u.uRay.value.set(d.trackW / d.f, d.trackH / d.f, 0, 0);
    u.uTexel.value.set(2 / w, 2 / h);
    const { R, t } = d;
    const c = [0, 1, 2].map((i) => -(R[i] * t[0] + R[3 + i] * t[1] + R[6 + i] * t[2]));
    u.uPose.value.set(R[0], R[3], R[6], c[0], R[1], R[4], R[7], c[1], R[2], R[5], R[8], c[2], 0, 0, 0, 1);
    // Colour range follows the scene, slowly.
    const s = Float32Array.from({ length: 200 }, (_, i) => 1 / Math.max(0.03, d.a * d.value[Math.floor(((i + 0.5) / 200) * d.value.length)] + d.b)).sort();
    const near = Math.max(0.25, s[4] * 0.9);
    const far = Math.min(12, Math.max(near * 1.6, s[192] * 1.05));
    const k = this.hasDepth ? 0.12 : 1;
    u.uRange.value.x += k * (near - u.uRange.value.x);
    u.uRange.value.y += k * (far - u.uRange.value.y);
    this.hasDepth = true;
  }

  clearDepth() { this.hasDepth = false; }

  // ---- items ---------------------------------------------------------------------------------------------------------

  #buildItems() {
    this.scene = new THREE.Scene();
    this.sun = new THREE.DirectionalLight(0xffffff, 1.3);
    this.sun.position.set(1.2, 3, 1.4);
    this.sky = new THREE.HemisphereLight(0xffffff, 0xb0a090, 0.45);
    this.scene.add(this.sun, this.sky);
    this.pmrem = new THREE.PMREMGenerator(this.renderer);
    // Until the camera has looked around, a plain soft room.
    const w = 64;
    const h = 32;
    const px = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const up = 1 - y / h;
      const lamp = Math.exp(-(((x - 20) / 7) ** 2) - (((y - 8) / 4) ** 2)) * 110;
      const v = 82 + 95 * up + lamp;
      px.set([v, v, v * 1.02, 255], (y * w + x) * 4);
    }
    this.setAround(px, w, h, [0.55, 0.55, 0.55]);
    this.#buildReticle();
    this.#buildShadowBaker();
  }

  /** What the room looks like in every direction, for reflections and overall light. */
  setAround(pixels, w, h, mean) {
    const t = new THREE.DataTexture(new Uint8Array(pixels.buffer, pixels.byteOffset, pixels.length), w, h);
    t.mapping = THREE.EquirectangularReflectionMapping;
    t.colorSpace = THREE.SRGBColorSpace;
    t.flipY = true;
    t.minFilter = t.magFilter = THREE.LinearFilter;
    t.wrapS = THREE.RepeatWrapping;
    t.needsUpdate = true;
    const old = this.around;
    this.around = this.pmrem.fromEquirectangular(t);
    this.scene.environment = this.around.texture;
    old?.dispose();
    t.dispose();
    const v = Math.max(0.05, 0.3 * mean[0] + 0.59 * mean[1] + 0.11 * mean[2]);
    const tint = new THREE.Color(mean[0] / v, mean[1] / v, mean[2] / v).lerp(new THREE.Color(1, 1, 1), 0.45);
    this.sun.color.copy(tint);
    this.sky.color.copy(tint);
    this.light = Math.min(1.3, 0.55 + v * 1.1);
  }

  /** Make a material step aside for real things in front of it. */
  hideable(material) {
    if (material.userData.hideable) return;
    material.userData.hideable = true;
    if (material.isShaderMaterial) {
      material.defines = { ...material.defines, OCCLUDE: 1 };
      Object.assign(material.uniforms, this.hide);
      material.fragmentShader = HIDE + material.fragmentShader;
      return;
    }
    material.onBeforeCompile = (s) => {
      Object.assign(s.uniforms, this.hide);
      s.vertexShader = `varying float vAway;\n${s.vertexShader}`.replace('#include <project_vertex>', '#include <project_vertex>\nvAway = -mvPosition.z;');
      s.fragmentShader = `varying float vAway;\n${HIDE}\n${s.fragmentShader}`.replace(/void main\(\)\s*\{/, 'void main() {\n  if (hiddenBy(vAway) > 0.004 + 0.992 * grain()) discard;');
    };
    material.customProgramCacheKey = () => 'hideable';
  }

  prepare(object) {
    object.traverse((o) => {
      if (!o.material) return;
      for (const m of [o.material].flat()) this.hideable(m);
    });
  }

  #buildReticle() {
    const m = new THREE.ShaderMaterial({
      transparent: true, depthTest: false, depthWrite: false, side: THREE.DoubleSide,
      uniforms: { uShow: { value: 0 }, uTurn: { value: 0 } },
      vertexShader: 'varying vec2 vP; void main() { vP = uv * 2.0 - 1.0; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      fragmentShader: `
        varying vec2 vP; uniform float uShow;
        float ring(float r, float w) { float d = abs(length(vP) - r); float f = fwidth(length(vP)); return 1.0 - smoothstep(w - f, w + f, d); }
        float bar(vec2 p, float l, float w) { vec2 f = fwidth(p); return (1.0 - smoothstep(w - f.y, w + f.y, abs(p.y))) * (1.0 - smoothstep(l - f.x, l + f.x, abs(p.x))); }
        void main() {
          float shape = max(ring(0.8, 0.035), max(bar(vP, 0.22, 0.03), bar(vP.yx, 0.22, 0.03)));
          float edge = max(ring(0.8, 0.075), max(bar(vP, 0.265, 0.07), bar(vP.yx, 0.265, 0.07)));
          vec3 c = mix(vec3(0.14, 0.26, 0.85), vec3(1.0), shape);
          gl_FragColor = vec4(c, edge * uShow);
        }`,
    });
    this.reticle = new THREE.Mesh(new THREE.PlaneGeometry(0.2, 0.2), m);
    this.reticle.renderOrder = 50;
    this.reticle.visible = false;
    this.scene.add(this.reticle);
  }

  // Soft shadows: each item is photographed from beneath once, blurred, and laid under it.
  #buildShadowBaker() {
    const size = 192;
    const target = () => new THREE.WebGLRenderTarget(size, size, { minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: false });
    this.bake = {
      size, a: target(), b: target(),
      height: new THREE.ShaderMaterial({
        side: THREE.DoubleSide, uniforms: { uTop: { value: 1 } },
        vertexShader: 'varying float h; void main() { vec4 p = modelMatrix * vec4(position, 1.0); h = p.y; gl_Position = projectionMatrix * viewMatrix * p; }',
        fragmentShader: 'varying float h; uniform float uTop; void main() { float t = clamp(h / uTop, 0.0, 1.0); gl_FragColor = vec4(exp(-t * 5.0), 1.0 - t * 0.7, 0.0, 1.0); }',
      }),
      blur: new THREE.ShaderMaterial({
        depthTest: false, depthWrite: false, uniforms: { map: { value: null }, uStep: { value: new THREE.Vector2() } },
        vertexShader: 'varying vec2 vU; void main() { vU = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
        fragmentShader: `varying vec2 vU; uniform sampler2D map; uniform vec2 uStep;
          void main() { vec4 s = vec4(0.0); float w = 0.0; for (int i = -8; i <= 8; i++) { float k = exp(-float(i * i) / 26.0); vec4 q = texture2D(map, vU + uStep * float(i)); s += vec4(texture2D(map, vU + uStep * float(i) * 0.35).r, q.g, 0.0, 1.0) * k; w += k; } gl_FragColor = s / w; }`,
      }),
      camera: new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 4),
      quad: new THREE.Mesh(new THREE.PlaneGeometry(2, 2)),
    };
    this.bake.quad.frustumCulled = false;
  }

  /** A shadow decal for an item. `wall` items cast onto the wall behind them. */
  shadowFor(item) {
    const { group, on } = item;
    const { bake, renderer: r } = this;
    const holder = new THREE.Scene();
    const turned = new THREE.Group();
    if (on === 'wall') turned.rotation.x = -Math.PI / 2;        // back to the ground
    const parent = group.parent;
    turned.add(group);
    holder.add(turned);
    const bounds = new THREE.Box3().setFromObject(turned);
    if (bounds.isEmpty()) { parent?.add(group); return null; }
    const pad = 0.12;
    const half = Math.max(0.12, Math.abs(bounds.min.x), Math.abs(bounds.max.x), Math.abs(bounds.min.z), Math.abs(bounds.max.z)) + pad;
    const cam = bake.camera;
    cam.left = -half; cam.right = half; cam.top = half; cam.bottom = -half; cam.near = 0; cam.far = 3;
    cam.position.set(0, -0.02, 0);
    cam.up.set(0, 0, 1);
    cam.lookAt(0, 1, 0);
    cam.updateProjectionMatrix();
    cam.updateMatrixWorld();
    bake.height.uniforms.uTop.value = Math.min(1.1, Math.max(0.25, bounds.max.y));
    const skipped = [];
    group.traverse((o) => { if (o.visible && (o.isPoints || o.userData.billboard || (o.material && !o.material.colorWrite))) { o.visible = false; skipped.push(o); } });
    const clear = r.getClearColor(new THREE.Color());
    const alpha = r.getClearAlpha();
    r.setClearColor(0x000000, 0);
    holder.overrideMaterial = bake.height;
    r.setRenderTarget(bake.a); r.clear(); r.render(holder, cam);
    const out = new THREE.WebGLRenderTarget(bake.size, bake.size, { minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: false });
    const pass = (from, to, x, y) => {
      bake.blur.uniforms.map.value = from.texture;
      bake.blur.uniforms.uStep.value.set(x, y);
      bake.quad.material = bake.blur;
      r.setRenderTarget(to); r.clear(); r.render(bake.quad, cam);
    };
    const s = (0.018 / half) * 0.5;
    pass(bake.a, bake.b, s, 0); pass(bake.b, bake.a, 0, s); pass(bake.a, bake.b, s * 0.6, 0); pass(bake.b, out, 0, s * 0.6);
    r.setRenderTarget(null);
    r.setClearColor(clear, alpha);
    skipped.forEach((o) => { o.visible = true; });
    turned.remove(group);
    parent?.add(group);
    const material = new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1,
      uniforms: { map: { value: out.texture }, uStrength: { value: 1 } },
      vertexShader: 'varying vec2 vU; varying float vDepth; void main() { vU = uv; vec4 p = modelViewMatrix * vec4(position, 1.0); vDepth = -p.z; gl_Position = projectionMatrix * p; }',
      fragmentShader: `varying vec2 vU; varying float vDepth; uniform sampler2D map; uniform float uStrength;
        void main() { vec4 q = texture2D(map, vU); float a = max(q.r * 0.62, q.g * 0.36) * uStrength;
          vec2 e = smoothstep(0.0, 0.06, vU) * smoothstep(0.0, 0.06, 1.0 - vU);
          gl_FragColor = vec4(0.02, 0.025, 0.06, a * e.x * e.y);
          #ifdef OCCLUDE
            gl_FragColor.a *= 1.0 - hiddenBy(vDepth - 0.03);
          #endif
        }`,
    });
    this.hideable(material);
    const g = new THREE.PlaneGeometry(2 * half, 2 * half);
    if (on === 'wall') g.translate(0.012, -0.03, 0.002); else g.rotateX(-Math.PI / 2).translate(0, 0.003, 0);
    // Seen from below, left and right swap.
    const uv = g.attributes.uv;
    for (let i = 0; i < uv.count; i++) uv.setX(i, 1 - uv.getX(i));
    const decal = new THREE.Mesh(g, material);
    decal.renderOrder = -5;
    decal.userData.free = () => { out.dispose(); g.dispose(); material.dispose(); };
    return decal;
  }

  // ---- one picture --------------------------------------------------------------------------------------------------------

  setView(view) { this.view = view; }

  render(dt, camera = this.camera) {
    const r = this.renderer;
    this.time += dt;
    const { view } = this;
    const outside = view === 'model';
    this.dim.now += (this.dim.want - this.dim.now) * Math.min(1, dt * 5);
    const back = this.backdropMaterial.uniforms;
    back.uDim.value = this.dim.now;
    back.uFade.value += ((view === 'mesh' ? 0.55 : 0) - back.uFade.value) * Math.min(1, dt * 6);
    const level = (this.light ?? 1) * (outside ? 1 : 1 - 0.72 * this.dim.now);
    this.sun.intensity = 1.35 * level;
    this.sky.intensity = 0.5 * level;
    this.scene.environmentIntensity = 1.1 * level;
    const M = this.roomMaterials;
    for (const m of Object.values(M)) { m.uniforms.uTime.value = this.time; }

    if (!outside) {
      // 1. where real things are
      const gl = r.getContext();
      const wipe = (target) => { r.setRenderTarget(target); gl.clearBufferfv(gl.COLOR, 0, [FAR, 0, 0, 1]); r.clear(false, true, false); };
      wipe(this.roomDepth);
      if (this.chunks.size) { this.room.overrideMaterial = M.depth; r.render(this.room, camera); }
      wipe(this.liveDepth);
      if (this.hasDepth) { this.liveMesh.material = this.liveMaterials.depth; r.render(this.live, camera); }
      r.setRenderTarget(null);
      r.setClearColor(0x000000, 1);
      r.clear();
      // 2. the picture, or the relief map in its place
      r.render(this.backdrop, camera);
      if (view === 'depth' && this.hasDepth) { this.liveMesh.material = this.liveMaterials.relief; r.render(this.live, camera); }
      // 3. light from lamps, then the net
      const lit = this.lights.filter((l) => l.power > 0).slice(0, 4);
      if (this.chunks.size && (lit.length || view === 'mesh')) {
        this.room.overrideMaterial = M.block; M.block.uniforms.uFall.value = 0; r.render(this.room, camera);
        if (lit.length && view !== 'depth') {
          const u = M.glow.uniforms;
          u.uCount.value = lit.length;
          const boost = 0.16 + 0.5 * this.dim.now;
          lit.forEach((l, i) => { u.uAt.value[i].set(l.at.x, l.at.y, l.at.z, l.power * boost * l.scale); u.uTint.value[i].copy(l.color); });
          this.room.overrideMaterial = M.glow; r.render(this.room, camera);
          if (this.hasDepth) { this.liveMesh.material = this.liveMaterials.glow; r.render(this.live, camera); }
        }
        if (view === 'mesh') { M.net.uniforms.uFall.value = 1; this.room.overrideMaterial = M.net; r.render(this.room, camera); }
        r.clear(false, true, true);
      }
      this.hide.uHide.value = this.hiding === false ? 0 : 1;
    } else {
      r.setRenderTarget(null);
      r.setClearColor(0xffffff, 1);
      r.clear();
      r.render(this.paper, camera);
      this.room.overrideMaterial = M.model; r.render(this.room, camera);
      this.hide.uHide.value = 0;
    }
    this.reticle.visible = !outside && this.reticle.material.uniforms.uShow.value > 0.01;
    // flames and the like always face the viewer, but stay upright
    this.scene.traverseVisible((o) => {
      if (!o.userData.billboard) return;
      const a = o.getWorldPosition(new THREE.Vector3());
      const yaw = Math.atan2(camera.position.x - a.x, camera.position.z - a.z);
      const q = o.parent.getWorldQuaternion(new THREE.Quaternion()).invert();
      o.quaternion.copy(q).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), yaw));
    });
    r.render(this.scene, camera);
  }

  /** The current picture as an image file. */
  async photo(camera = this.camera) {
    const show = this.reticle.material.uniforms.uShow.value;
    this.reticle.material.uniforms.uShow.value = 0;
    this.render(0, camera);
    this.reticle.material.uniforms.uShow.value = show;
    return new Promise((ok) => { this.canvas.toBlob(ok, 'image/jpeg', 0.93); });
  }
}
