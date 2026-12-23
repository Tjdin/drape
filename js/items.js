// Everything you can put in the room. Built from code, in metres, standing on y = 0
// (or, for things that hang, with their back against z = 0 and facing +z).

import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

const INK = 0x10163a;
const COBALT = 0x2342d8;
const RED = 0xe9304a;
const YELLOW = 0xf6bd1b;

export const CATALOG = [
  { id: 'chair', name: 'Armchair', on: 'floor' },
  { id: 'plant', name: 'Plant', on: 'floor' },
  { id: 'lamp', name: 'Lamp', on: 'floor', light: true },
  { id: 'trapdoor', name: 'Trapdoor', on: 'floor' },
  { id: 'window', name: 'Window', on: 'wall' },
  { id: 'fire', name: 'Campfire', on: 'floor', light: true },
  { id: 'ball', name: 'Ball', on: 'air' },
  { id: 'mirror', name: 'Mirror ball', on: 'floor' },
  { id: 'balloons', name: 'Balloons', on: 'floor' },
  { id: 'picture', name: 'Your photo', on: 'wall' },
  { id: 'table', name: 'Side table', on: 'floor' },
  { id: 'duck', name: 'Duck', on: 'floor' },
];

// ---- small helpers ---------------------------------------------------------------------------------

const cache = new Map();
const once = (key, make) => { if (!cache.has(key)) cache.set(key, make()); return cache.get(key); };

function canvasTexture(w, h, draw, { repeat, data = false } = {}) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  draw(c.getContext('2d'), w, h);
  const t = new THREE.CanvasTexture(c);
  if (!data) t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  if (repeat) { t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(...repeat); }
  return t;
}

// A steady stream of numbers, so every plant has the same leaves.
function random(seed) {
  let s = seed;
  return () => { s = (s * 16807) % 2147483647; return (s - 1) / 2147483646; };
}

const weave = () => once('weave', () => canvasTexture(64, 64, (g) => {
  g.fillStyle = '#808080'; g.fillRect(0, 0, 64, 64);
  for (let y = 0; y < 64; y += 8) for (let x = 0; x < 64; x += 8) {
    const over = ((x + y) / 8) % 2;
    const q = g.createLinearGradient(x, y, over ? x + 8 : x, over ? y : y + 8);
    q.addColorStop(0, '#4a4a4a'); q.addColorStop(0.5, '#d8d8d8'); q.addColorStop(1, '#4a4a4a');
    g.fillStyle = q; g.fillRect(x, y, 8, 8);
  }
}, { repeat: [7, 7], data: true }));

const fabric = (color) => once(`fabric${color}`, () => new THREE.MeshStandardMaterial({ color, roughness: 0.95, bumpMap: weave(), bumpScale: 0.6 }));

const grain = () => once('grain', () => canvasTexture(256, 256, (g) => {
  g.fillStyle = '#c08a55'; g.fillRect(0, 0, 256, 256);
  const r = random(11);
  for (let i = 0; i < 90; i++) {
    const x = r() * 256;
    g.strokeStyle = `rgba(${r() > 0.5 ? '98,58,26' : '224,174,120'},${0.08 + r() * 0.2})`;
    g.lineWidth = 0.6 + r() * 2.4;
    g.beginPath(); g.moveTo(x, 0);
    g.bezierCurveTo(x + r() * 16 - 8, 85, x + r() * 16 - 8, 170, x + r() * 10 - 5, 256);
    g.stroke();
  }
}));
const wood = (tint = 0xffffff) => once(`wood${tint}`, () => new THREE.MeshStandardMaterial({ map: grain(), color: tint, roughness: 0.55 }));

function mesh(geometry, material, x = 0, y = 0, z = 0) {
  const m = new THREE.Mesh(geometry, material);
  m.position.set(x, y, z);
  return m;
}
const box = (w, h, d, r = 0.02, s = 4) => new RoundedBoxGeometry(w, h, d, s, r);

/** A straight rod between two points. */
function rod(a, b, r0, r1 = r0, sides = 14) {
  const A = new THREE.Vector3(...a);
  const B = new THREE.Vector3(...b);
  const g = new THREE.CylinderGeometry(r1, r0, A.distanceTo(B), sides);
  g.applyQuaternion(new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), B.clone().sub(A).normalize()));
  g.translate((A.x + B.x) / 2, (A.y + B.y) / 2, (A.z + B.z) / 2);
  return g;
}

const lathe = (points, n = 48) => new THREE.LatheGeometry(points.map(([x, y]) => new THREE.Vector2(x, y)), n);

// ---- the things themselves ----------------------------------------------------------------------------

const build = {
  chair() {
    const g = new THREE.Group();
    const cloth = fabric(YELLOW);
    const legs = wood(0xb98a62);
    g.add(mesh(box(0.8, 0.17, 0.74, 0.055), cloth, 0, 0.26, 0));
    const back = mesh(box(0.8, 0.64, 0.17, 0.08), cloth, 0, 0.61, -0.31);
    back.rotation.x = -0.16;
    g.add(back);
    for (const s of [-1, 1]) {
      const arm = mesh(box(0.14, 0.36, 0.76, 0.065), cloth, s * 0.39, 0.43, 0.01);
      arm.rotation.z = -s * 0.05;
      g.add(arm);
    }
    g.add(mesh(box(0.63, 0.15, 0.6, 0.065), cloth, 0, 0.41, 0.06));
    const pillow = mesh(box(0.42, 0.34, 0.13, 0.062), fabric(COBALT), 0.05, 0.63, -0.13);
    pillow.rotation.set(-0.32, 0.08, 0.12);
    g.add(pillow);
    for (const x of [-1, 1]) for (const z of [-1, 1]) g.add(new THREE.Mesh(rod([x * 0.34, 0, z * 0.31], [x * 0.3, 0.19, z * 0.27], 0.014, 0.024), legs));
    return { group: g };
  },

  plant() {
    const g = new THREE.Group();
    const pot = once('pot', () => new THREE.MeshStandardMaterial({ color: COBALT, roughness: 0.28 }));
    g.add(new THREE.Mesh(once('potShape', () => lathe([[0, 0], [0.13, 0], [0.145, 0.01], [0.185, 0.25], [0.195, 0.29], [0.19, 0.3], [0.178, 0.295], [0.17, 0.25], [0, 0.25]])), pot));
    g.add(mesh(once('soil', () => new THREE.CircleGeometry(0.172, 28).rotateX(-Math.PI / 2)), once('soilM', () => new THREE.MeshStandardMaterial({ color: 0x3a2a20, roughness: 1 })), 0, 0.262, 0));
    const { stems, leaves } = once('foliage', () => {
      const r = random(5);
      const stalks = [];
      const blades = [];
      const leaf = leafGeometry();
      for (let s = 0; s < 4; s++) {
        const turn = s * 1.7 + 0.4;
        const lean = 0.1 + r() * 0.13;
        const top = 0.62 + r() * 0.34;
        const curve = new THREE.CatmullRomCurve3([0, 0.35, 0.7, 1].map((t) => new THREE.Vector3(Math.cos(turn) * (0.04 + lean * t * t * 1.6), 0.24 + top * t, Math.sin(turn) * (0.04 + lean * t * t * 1.6))));
        stalks.push(new THREE.TubeGeometry(curve, 14, 0.0085, 7));
        const n = 9;
        for (let i = 0; i < n; i++) {
          const t = 0.22 + (0.78 * i) / (n - 1);
          const p = curve.getPoint(t);
          const spin = i * 2.4 + s;
          const size = 0.17 + 0.13 * Math.sin(Math.PI * Math.min(1, t * 0.95)) + r() * 0.03;
          const lift = 0.95 - t * 1.05 + r() * 0.2;
          const m = new THREE.Matrix4().compose(p, new THREE.Quaternion().setFromEuler(new THREE.Euler(lift, spin, 0, 'YXZ')), new THREE.Vector3(size * 0.62, size, size));
          const b = leaf.clone().applyMatrix4(m);
          const shade = 0.75 + r() * 0.4;
          const c = b.attributes.color;
          for (let k = 0; k < c.count; k++) c.setXYZ(k, c.getX(k) * shade, c.getY(k) * shade, c.getZ(k) * shade);
          blades.push(b);
        }
      }
      return { stems: mergeGeometries(stalks), leaves: mergeGeometries(blades) };
    });
    g.add(new THREE.Mesh(stems, once('stemM', () => new THREE.MeshStandardMaterial({ color: 0x5b6b35, roughness: 0.8 }))));
    const top = new THREE.Mesh(leaves, once('leafM', () => new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.42, side: THREE.DoubleSide })));
    g.add(top);
    return { group: g, update(t) { top.rotation.z = Math.sin(t * 0.9) * 0.006; top.rotation.x = Math.sin(t * 0.7 + 1) * 0.006; } };
  },

  lamp() {
    const g = new THREE.Group();
    const metal = once('lampMetal', () => new THREE.MeshStandardMaterial({ color: INK, roughness: 0.35, metalness: 0.6 }));
    g.add(new THREE.Mesh(once('lampBase', () => lathe([[0, 0], [0.15, 0], [0.152, 0.012], [0.14, 0.022], [0.02, 0.03], [0.011, 0.05], [0, 0.05]])), metal));
    g.add(new THREE.Mesh(once('lampPole', () => rod([0, 0.03, 0], [0, 1.4, 0], 0.0095)), metal));
    const shade = new THREE.Mesh(once('lampShade', () => new THREE.CylinderGeometry(0.17, 0.225, 0.27, 48, 1, true)), new THREE.MeshStandardMaterial({ color: 0xfff3dd, emissive: 0xffb765, emissiveIntensity: 1.25, roughness: 0.9, side: THREE.DoubleSide }));
    shade.position.y = 1.4;
    const bulb = mesh(once('bulb', () => new THREE.SphereGeometry(0.045, 20, 14)), new THREE.MeshBasicMaterial({ color: 0xfff1d6 }), 0, 1.36, 0);
    for (const y of [1.265, 1.535]) g.add(mesh(once(`lampRing${y}`, () => new THREE.TorusGeometry(y < 1.4 ? 0.225 : 0.17, 0.004, 8, 60).rotateX(Math.PI / 2)), metal, 0, y, 0));
    g.add(shade, bulb);
    const light = { offset: new THREE.Vector3(0, 1.36, 0), color: new THREE.Color(1, 0.7, 0.4), power: 1.15 };
    return {
      group: g,
      light,
      toggle() {
        light.off = !light.off;
        shade.material.emissiveIntensity = light.off ? 0 : 1.25;
        bulb.material.color.set(light.off ? 0x9a9488 : 0xfff1d6);
      },
    };
  },

  table() {
    const g = new THREE.Group();
    g.add(mesh(once('tableTop', () => {
      const q = lathe([[0, 0], [0.235, 0], [0.25, 0.008], [0.253, 0.018], [0.248, 0.026], [0.235, 0.03], [0, 0.03]], 64);
      const { position, uv } = q.attributes;                    // straight boards, not a pie chart
      for (let i = 0; i < position.count; i++) uv.setXY(i, position.getX(i) * 1.9 + 0.5, position.getZ(i) * 1.9 + 0.5);
      return q;
    }), wood(0xe9c7a0), 0, 0.44, 0));
    for (let i = 0; i < 3; i++) {
      const a = (i * 2 * Math.PI) / 3 + 0.4;
      g.add(new THREE.Mesh(rod([Math.cos(a) * 0.2, 0, Math.sin(a) * 0.2], [Math.cos(a) * 0.12, 0.445, Math.sin(a) * 0.12], 0.011, 0.018), wood(0xb98a62)));
    }
    return { group: g };
  },

  fire() {
    const g = new THREE.Group();
    const r = random(21);
    const stone = once('stoneM', () => new THREE.MeshStandardMaterial({ color: 0x8d8f98, roughness: 0.95, flatShading: true }));
    for (let i = 0; i < 11; i++) {
      const s = once(`stone${i % 4}`, () => {
        const q = new THREE.IcosahedronGeometry(1, 1);
        const p = q.attributes.position;
        const v = new THREE.Vector3();
        for (let k = 0; k < p.count; k++) {
          v.fromBufferAttribute(p, k);
          v.multiplyScalar(1 + 0.22 * Math.sin(v.x * 3.1 + i * 2) * Math.cos(v.y * 2.7 + i) + 0.1 * Math.sin(v.z * 5 + i));
          p.setXYZ(k, v.x, v.y, v.z);
        }
        q.computeVertexNormals();
        return q;
      });
      const a = (i * 2 * Math.PI) / 11;
      const m = mesh(s, stone, Math.cos(a) * 0.31, 0.045, Math.sin(a) * 0.31);
      m.scale.set(0.085 + r() * 0.02, 0.062 + r() * 0.02, 0.075 + r() * 0.015);
      m.rotation.set(r() * 0.4, r() * 6, r() * 0.4);
      g.add(m);
    }
    const bark = once('bark', () => new THREE.MeshStandardMaterial({ color: 0x4d3323, roughness: 1 }));
    for (let i = 0; i < 6; i++) {
      const a = (i * Math.PI) / 3 + 0.2;
      g.add(new THREE.Mesh(rod([Math.cos(a) * 0.21, 0.02, Math.sin(a) * 0.21], [Math.cos(a + 2.8) * 0.045, 0.27, Math.sin(a + 2.8) * 0.045], 0.03, 0.022, 9), bark));
    }
    g.add(mesh(once('coals', () => new THREE.CircleGeometry(0.2, 24).rotateX(-Math.PI / 2)), once('coalsM', () => new THREE.MeshBasicMaterial({ color: 0xff5a1c, transparent: true, opacity: 0.75, map: glowTexture(), depthWrite: false })), 0, 0.02, 0));
    const flames = [];
    for (let i = 0; i < 5; i++) {
      const m = new THREE.Mesh(once('flameShape', () => new THREE.PlaneGeometry(0.34, 0.56, 1, 1).translate(0, 0.27, 0)), flameMaterial(i));
      m.position.set(Math.cos(i * 2.5) * 0.05 * (i ? 1 : 0), 0.04, Math.sin(i * 2.5) * 0.05 * (i ? 1 : 0));
      m.scale.setScalar(i ? 0.72 : 1);
      m.userData.billboard = true;
      m.renderOrder = 6;
      flames.push(m);
      g.add(m);
    }
    const sparks = new Float32Array(26 * 3);
    const life = Float32Array.from({ length: 26 }, () => r());
    const cloud = new THREE.Points(new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(sparks, 3)), new THREE.PointsMaterial({ color: 0xffb347, size: 0.012, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, map: glowTexture() }));
    cloud.frustumCulled = false;
    cloud.renderOrder = 7;
    g.add(cloud);
    const light = { offset: new THREE.Vector3(0, 0.34, 0), color: new THREE.Color(1, 0.45, 0.16), power: 1.1 };
    return {
      group: g,
      light,
      update(t, dt) {
        for (const f of flames) f.material.uniforms.t.value = t;
        for (let i = 0; i < life.length; i++) {
          life[i] += dt * (0.35 + (i % 5) * 0.08);
          if (life[i] > 1) life[i] -= 1;
          const q = life[i];
          const a = i * 2.4 + q * 3;
          sparks[i * 3] = Math.cos(a) * (0.05 + q * 0.12); sparks[i * 3 + 1] = 0.1 + q * 0.95; sparks[i * 3 + 2] = Math.sin(a) * (0.05 + q * 0.12);
        }
        cloud.geometry.attributes.position.needsUpdate = true;
        light.power = 1.05 + 0.16 * Math.sin(t * 11) * Math.sin(t * 7.3) + 0.09 * Math.sin(t * 23.7);
      },
    };
  },

  mirror() {
    const g = new THREE.Group();
    g.add(mesh(once('mirrorS', () => new THREE.SphereGeometry(0.2, 64, 40)), once('mirrorM', () => new THREE.MeshStandardMaterial({ color: 0xffffff, metalness: 1, roughness: 0.02, envMapIntensity: 1.1 })), 0, 0.2, 0));
    return { group: g };
  },

  ball() {
    const g = new THREE.Group();
    g.add(mesh(once('ballS', () => new THREE.SphereGeometry(0.1, 36, 24)), once('ballM', () => new THREE.MeshStandardMaterial({
      roughness: 0.32,
      map: canvasTexture(256, 128, (c) => {
        const colours = ['#ffffff', '#2342d8', '#ffffff', '#e9304a', '#ffffff', '#f6bd1b'];
        colours.forEach((q, i) => { c.fillStyle = q; c.fillRect((i * 256) / 6, 0, 256 / 6 + 1, 128); });
        c.fillStyle = '#ffffff'; c.fillRect(0, 0, 256, 9); c.fillRect(0, 119, 256, 9);
      }),
    })), 0, 0.1, 0));
    return { group: g };
  },

  balloons() {
    const g = new THREE.Group();
    const skin = once('balloonS', () => {
      const pts = [];
      for (let i = 0; i <= 26; i++) {
        const t = i / 26;
        const a = t * Math.PI;
        pts.push([Math.max(0.0001, Math.sin(a) * 0.145 * (0.82 + 0.18 * t)), 0.18 - Math.cos(a) * 0.18]);
      }
      pts[0][0] = 0.006; pts.unshift([0.014, -0.022], [0.007, -0.008]);
      return lathe(pts, 40);
    });
    g.add(mesh(once('weight', () => box(0.085, 0.06, 0.085, 0.012)), once('weightM', () => new THREE.MeshStandardMaterial({ color: INK, roughness: 0.6 })), 0, 0.03, 0));
    const line = once('stringM', () => new THREE.MeshStandardMaterial({ color: 0xf4f4f8, roughness: 0.8 }));
    const set = [[COBALT, 1.32, -0.13, 0.03], [RED, 1.58, 0.05, -0.09], [YELLOW, 1.2, 0.15, 0.1]].map(([color, y, x, z], i) => {
      const pivot = new THREE.Group();
      pivot.position.y = 0.055;
      const m = mesh(skin, once(`balloon${color}`, () => new THREE.MeshPhysicalMaterial({ color, roughness: 0.16, clearcoat: 0.6, clearcoatRoughness: 0.08 })), x, y, z);
      m.rotation.set(z * 0.5, 0, -x * 0.6);
      pivot.add(m);
      const curve = new THREE.CatmullRomCurve3([new THREE.Vector3(0, 0, 0), new THREE.Vector3(x * 0.25, y * 0.4, z * 0.3), new THREE.Vector3(x, y - 0.02, z)]);
      pivot.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 18, 0.0016, 5), line));
      g.add(pivot);
      return { pivot, i };
    });
    return {
      group: g,
      update(t) {
        for (const { pivot, i } of set) { pivot.rotation.z = 0.035 * Math.sin(t * 0.8 + i * 1.9); pivot.rotation.x = 0.03 * Math.sin(t * 0.63 + i * 2.6); }
      },
    };
  },

  duck() {
    const g = new THREE.Group();
    const skin = once('duckM', () => new THREE.MeshPhysicalMaterial({ color: 0xffc814, roughness: 0.34, clearcoat: 0.5, clearcoatRoughness: 0.2 }));
    const body = once('duckBody', () => {
      const s = new THREE.SphereGeometry(1, 40, 28);
      const p = s.attributes.position;
      for (let i = 0; i < p.count; i++) {
        let x = p.getX(i); let y = p.getY(i); const z = p.getZ(i);
        const tail = Math.max(0, -x - 0.35);
        y += tail * tail * 1.7;
        if (y < 0) y *= 0.72;
        x *= 1 + 0.08 * y;
        p.setXYZ(i, x * 0.115, y * 0.075, z * (0.086 - 0.02 * tail));
      }
      s.computeVertexNormals();
      return s.translate(0, 0.055, 0);
    });
    g.add(new THREE.Mesh(body, skin));
    g.add(mesh(once('duckHead', () => new THREE.SphereGeometry(0.056, 32, 24)), skin, 0.058, 0.163, 0));
    for (const s of [-1, 1]) {
      const wing = mesh(once('duckWing', () => new THREE.SphereGeometry(1, 24, 16).scale(0.055, 0.034, 0.016)), skin, -0.012, 0.082, s * 0.076);
      wing.rotation.set(s * -0.22, 0, 0.25);
      g.add(wing);
      g.add(mesh(once('duckEye', () => new THREE.SphereGeometry(0.0085, 14, 10)), once('duckEyeM', () => new THREE.MeshStandardMaterial({ color: 0x15131a, roughness: 0.12 })), 0.0975, 0.18, s * 0.0315));
    }
    const beak = once('beakM', () => new THREE.MeshStandardMaterial({ color: 0xff6a1f, roughness: 0.4 }));
    const upper = mesh(once('beakA', () => new THREE.SphereGeometry(1, 24, 14).scale(0.034, 0.009, 0.026)), beak, 0.118, 0.16, 0);
    upper.rotation.z = 0.16;
    g.add(upper, mesh(once('beakB', () => new THREE.SphereGeometry(1, 24, 14).scale(0.026, 0.008, 0.021)), beak, 0.111, 0.149, 0));
    g.rotation.y = -Math.PI / 2;                               // face the person
    const out = new THREE.Group();
    out.add(g);
    return { group: out };
  },

  trapdoor() {
    const g = new THREE.Group();
    const S = 0.72;
    const depth = 2.3;
    const trim = wood(0xc79468);
    const t = 0.055;
    for (const [w, d, x, z] of [[S + 2 * t, t, 0, -(S + t) / 2], [S + 2 * t, t, 0, (S + t) / 2], [t, S, -(S + t) / 2, 0], [t, S, (S + t) / 2, 0]]) g.add(mesh(box(w, 0.022, d, 0.006, 2), trim, x, 0.011, z));
    // the lid, thrown open
    const lid = new THREE.Group();
    lid.position.set(0, 0.022, -S / 2 - 0.01);
    for (let i = 0; i < 5; i++) lid.add(mesh(once('plank', () => box(S / 5 - 0.006, 0.026, S, 0.005, 2)), trim, -S / 2 + (i + 0.5) * (S / 5), 0.013, S / 2));
    for (const z of [0.14, 0.58]) lid.add(mesh(once('batten', () => box(S * 0.94, 0.02, 0.06, 0.005, 2)), wood(0x9a6d48), 0, -0.01, z));
    const ring = mesh(once('ring', () => new THREE.TorusGeometry(0.035, 0.006, 10, 30)), once('ringM', () => new THREE.MeshStandardMaterial({ color: 0x30343f, metalness: 0.85, roughness: 0.4 })), 0, 0.045, S - 0.11);
    lid.add(ring);
    lid.rotation.x = -1.95;
    g.add(lid);
    // what is below, seen only through the opening
    const inside = new THREE.Group();
    const brick = once('brick', () => canvasTexture(256, 512, (c, w, h) => {
      c.fillStyle = '#4a3f45'; c.fillRect(0, 0, w, h);
      const r = random(8);
      for (let y = 0, row = 0; y < h; y += 32, row++) for (let x = row % 2 ? -32 : 0; x < w; x += 64) {
        const v = 0.78 + r() * 0.36;
        c.fillStyle = `rgb(${Math.round(168 * v)},${Math.round(98 * v)},${Math.round(82 * v)})`;
        c.fillRect(x + 2, y + 2, 60, 28);
        c.fillStyle = 'rgba(255,220,190,.10)'; c.fillRect(x + 2, y + 2, 60, 5);
      }
    }));
    const wall = (rot, x, z) => {
      const m = new THREE.Mesh(once('shaft', () => {
        const q = new THREE.PlaneGeometry(S, depth, 1, 10);
        const n = q.attributes.position.count;
        const c = new Float32Array(n * 3);
        for (let i = 0; i < n; i++) {
          // lit from a lamp at the bottom, fading toward the hatch, with a little daylight at the lip
          const y = q.attributes.position.getY(i) / depth + 0.5;
          const warm = Math.exp(-(((y - 0.16) / 0.42) ** 2));
          const day = Math.max(0, (y - 0.82) / 0.18) * 0.5;
          c.set([0.1 + warm * 1.15 + day, 0.08 + warm * 0.78 + day, 0.11 + warm * 0.46 + day], i * 3);
        }
        q.setAttribute('color', new THREE.BufferAttribute(c, 3));
        return q;
      }), once('shaftM', () => new THREE.MeshBasicMaterial({ map: brick, vertexColors: true })));
      m.position.set(x, -depth / 2, z);
      m.rotation.y = rot;
      inside.add(m);
    };
    wall(0, 0, -S / 2); wall(Math.PI, 0, S / 2); wall(Math.PI / 2, -S / 2, 0); wall(-Math.PI / 2, S / 2, 0);
    inside.add(mesh(once('shaftFloor', () => new THREE.PlaneGeometry(S, S).rotateX(-Math.PI / 2)), once('shaftFloorM', () => new THREE.MeshBasicMaterial({ map: canvasTexture(128, 128, (c) => {
      const q = c.createRadialGradient(64, 64, 6, 64, 64, 92);
      q.addColorStop(0, '#ffdf9e'); q.addColorStop(0.35, '#d99a52'); q.addColorStop(1, '#5b3426');
      c.fillStyle = q; c.fillRect(0, 0, 128, 128);
    }) })), 0, -depth, 0));
    const rail = once('ladderM', () => new THREE.MeshBasicMaterial({ vertexColors: true }));
    inside.add(new THREE.Mesh(once('ladder', () => {
      const parts = [rod([-0.17, 0, 0], [-0.17, -depth, 0], 0.016), rod([0.17, 0, 0], [0.17, -depth, 0], 0.016)];
      for (let y = -0.18; y > -depth; y -= 0.27) parts.push(rod([-0.17, y, 0], [0.17, y, 0], 0.012));
      const q = mergeGeometries(parts).translate(0, 0, -S / 2 + 0.09);
      const p = q.attributes.position;
      const c = new Float32Array(p.count * 3);
      for (let i = 0; i < p.count; i++) {
        const warm = Math.exp(-(((-p.getY(i) / depth - 0.86) / 0.45) ** 2));
        const side = 0.75 + 0.25 * q.attributes.normal.getZ(i);
        c.set([(0.24 + warm * 0.9) * side, (0.17 + warm * 0.56) * side, (0.13 + warm * 0.26) * side], i * 3);
      }
      q.setAttribute('color', new THREE.BufferAttribute(c, 3));
      return q;
    }), rail));
    return { group: g, portal: { mask: mesh(once('hatchMask', () => new THREE.PlaneGeometry(S, S).rotateX(-Math.PI / 2)), null, 0, 0.004, 0), inside } };
  },

  window() {
    const g = new THREE.Group();
    const W = 0.92;
    const H = 1.16;
    const white = once('windowM', () => new THREE.MeshStandardMaterial({ color: 0xf7f7fb, roughness: 0.5 }));
    const f = 0.06;
    for (const [w, h, x, y] of [[W + 2 * f, f, 0, (H + f) / 2], [W + 2 * f, f, 0, -(H + f) / 2], [f, H, -(W + f) / 2, 0], [f, H, (W + f) / 2, 0]]) g.add(mesh(box(w, h, 0.05, 0.008, 2), white, x, y, 0.025));
    g.add(mesh(box(0.028, H, 0.028, 0.005, 2), white, 0, 0, 0.012), mesh(box(W, 0.028, 0.028, 0.005, 2), white, 0, 0.1, 0.012));
    g.add(mesh(box(W + 0.24, 0.03, 0.15, 0.008, 2), white, 0, -(H / 2 + f + 0.01), 0.07));
    const inside = new THREE.Group();
    const view = once('view', scenery);
    for (const { map, z, w, h, y } of view) {
      const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ map, transparent: true, depthWrite: false }));
      m.position.set(0, y, z);
      m.renderOrder = 3 - z * -0.001;
      inside.add(m);
    }
    // the thickness of the wall
    const reveal = once('revealM', () => new THREE.MeshBasicMaterial({ color: 0xdfe3f2, side: THREE.DoubleSide }));
    for (const [w, h, x, y, rx, ry] of [[0.16, H, -W / 2, 0, 0, Math.PI / 2], [0.16, H, W / 2, 0, 0, Math.PI / 2], [W, 0.16, 0, H / 2, Math.PI / 2, 0], [W, 0.16, 0, -H / 2, Math.PI / 2, 0]]) {
      const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), reveal);
      m.position.set(x, y, -0.08);
      m.rotation.set(rx, ry, 0);
      m.renderOrder = 4;
      inside.add(m);
    }
    return { group: g, portal: { mask: mesh(once('windowMask', () => new THREE.PlaneGeometry(W, H)), null, 0, 0, 0.002), inside }, height: 1.35 };
  },

  picture(photo) {
    const g = new THREE.Group();
    const ratio = photo ? photo.width / photo.height : 0.8;
    const long = 0.72;
    const w = ratio >= 1 ? long : long * ratio;
    const h = ratio >= 1 ? long / ratio : long;
    const rail = once('frameM', () => new THREE.MeshStandardMaterial({ color: 0x1b1f38, roughness: 0.4 }));
    const m = 0.055;
    const f = 0.024;
    const W = w + 2 * m;
    const H = h + 2 * m;
    for (const [a, b, x, y] of [[W + 2 * f, f, 0, (H + f) / 2], [W + 2 * f, f, 0, -(H + f) / 2], [f, H, -(W + f) / 2, 0], [f, H, (W + f) / 2, 0]]) g.add(mesh(box(a, b, 0.034, 0.004, 2), rail, x, y, 0.017));
    g.add(mesh(new THREE.PlaneGeometry(W, H), once('matM', () => new THREE.MeshStandardMaterial({ color: 0xfbfbfd, roughness: 0.95 })), 0, 0, 0.008));
    let map;
    if (photo) {
      map = new THREE.CanvasTexture(photo);
      map.colorSpace = THREE.SRGBColorSpace;
      map.anisotropy = 4;
    } else map = once('blankPhoto', () => canvasTexture(400, 500, (c, a, b) => {
      c.fillStyle = '#2342d8'; c.fillRect(0, 0, a, b);
      c.strokeStyle = 'rgba(255,255,255,.55)'; c.lineWidth = 2;
      for (let y = 25; y < b; y += 50) for (let x = 25; x < a; x += 50) { c.beginPath(); c.moveTo(x - 5, y); c.lineTo(x + 5, y); c.moveTo(x, y - 5); c.lineTo(x, y + 5); c.stroke(); }
    }));
    g.add(mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshStandardMaterial({ map, roughness: 0.35 }), 0, 0, 0.0095));
    return { group: g, height: 1.5 };
  },
};

/** Build one item. `photo` is a canvas for the picture frame; `model` a loaded 3D file: { scene, animations }. */
export function makeItem(id, { photo, model } = {}) {
  if (id === 'model') {
    // Someone's own file: stand it on the floor, and rescue sizes given in millimetres or centimetres.
    const inner = model.scene;
    const measure = () => { inner.updateMatrixWorld(true); return new THREE.Box3().setFromObject(inner, true); };
    const s = measure().getSize(new THREE.Vector3());
    let longest = Math.max(s.x, s.y, s.z) || 1;
    let k = longest > 600 ? 0.001 : longest > 20 ? 0.01 : 1;
    longest *= k;
    if (longest > 12 || longest < 0.03) k *= 0.6 / longest;
    inner.scale.multiplyScalar(k);
    // If it has movements recorded in it, play them.
    const moves = model.animations ?? [];
    const mixer = moves.length ? new THREE.AnimationMixer(inner) : null;
    let now = 0;
    let action = null;
    const play = (i) => {
      const next = mixer.clipAction(moves[i]);
      next.reset().play();
      if (action && action !== next) next.crossFadeFrom(action, 0.35, false);
      action = next;
      now = i;
    };
    if (mixer) { play(0); mixer.update(0); }
    const b = measure();
    const c = b.getCenter(new THREE.Vector3());
    inner.position.sub(new THREE.Vector3(c.x, b.min.y, c.z));
    const group = new THREE.Group();
    group.add(inner);
    return {
      id, on: 'floor', group,
      update: mixer ? (t, dt) => mixer.update(dt) : undefined,
      next: moves.length > 1 ? () => play((now + 1) % moves.length) : undefined,
    };
  }
  return { id, on: CATALOG.find((c) => c.id === id).on, ...build[id](photo) };
}

// ---- shapes and pictures used above ------------------------------------------------------------------------

function leafGeometry() {
  const n = 9;
  const pos = [];
  const col = [];
  const idx = [];
  for (let i = 0; i <= n; i++) {
    const t = i / n;
    const w = Math.sin(Math.PI * t ** 0.78) * 0.36 * (1 - 0.25 * t) + 0.012 * (1 - t);
    const droop = -0.42 * t * t;
    for (const s of [-1, 0, 1]) {
      pos.push(s * w, droop + Math.abs(s) * w * 0.28, t);
      const rib = s === 0 ? 1.35 : 1;
      col.push(0.07 * rib, (0.23 + 0.08 * t) * rib, 0.075 * rib);
    }
    if (i < n) for (const k of [0, 1]) { const a = i * 3 + k; idx.push(a, a + 1, a + 3, a + 1, a + 4, a + 3); }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

function glowTexture() {
  return once('glow', () => canvasTexture(64, 64, (c) => {
    const q = c.createRadialGradient(32, 32, 0, 32, 32, 32);
    q.addColorStop(0, '#fff'); q.addColorStop(0.35, 'rgba(255,255,255,.65)'); q.addColorStop(1, 'rgba(255,255,255,0)');
    c.fillStyle = q; c.fillRect(0, 0, 64, 64);
  }));
}

function flameMaterial(seed) {
  return new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, side: THREE.DoubleSide,
    blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
    uniforms: { t: { value: 0 }, seed: { value: seed * 7.31 } },
    vertexShader: 'varying vec2 vU; varying float vDepth; void main() { vU = uv; vec4 p = modelViewMatrix * vec4(position, 1.0); vDepth = -p.z; gl_Position = projectionMatrix * p; }',
    fragmentShader: `
      varying vec2 vU; varying float vDepth; uniform float t; uniform float seed;
      float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
      float noise(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
        return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y); }
      void main() {
        float y = vU.y;
        float n = noise(vec2(vU.x * 4.0 + seed, y * 3.2 - t * 2.1)) * 0.65 + noise(vec2(vU.x * 9.0 - seed, y * 7.0 - t * 3.6)) * 0.35;
        float x = (vU.x - 0.5) * 2.0 + (n - 0.5) * 0.9 * y;
        float body = 1.0 - abs(x) / (0.62 * pow(1.0 - y, 0.7) * smoothstep(-0.08, 0.16, y) + 0.001);
        float a = smoothstep(0.0, 0.55, body - (n - 0.35) * y * 1.5);
        vec3 c = mix(vec3(1.0, 0.24, 0.03), vec3(1.0, 0.78, 0.3), smoothstep(0.25, 0.95, body * (1.15 - y)));
        gl_FragColor = vec4(c * a * 1.2, a * 0.72);
        #ifdef OCCLUDE
          gl_FragColor *= 1.0 - hiddenBy(vDepth);
        #endif
      }`,
  });
}

/** The view out of the window: layers at different distances, so it shifts as you move. */
function scenery() {
  const sky = canvasTexture(512, 512, (c) => {
    const q = c.createLinearGradient(0, 0, 0, 512);
    q.addColorStop(0, '#3f7be0'); q.addColorStop(0.5, '#8fbdf5'); q.addColorStop(0.72, '#fbe3c0'); q.addColorStop(1, '#fbe3c0');
    c.fillStyle = q; c.fillRect(0, 0, 512, 512);
    const s = c.createRadialGradient(350, 300, 4, 350, 300, 150);
    s.addColorStop(0, 'rgba(255,250,225,1)'); s.addColorStop(0.13, 'rgba(255,240,200,.95)'); s.addColorStop(1, 'rgba(255,225,170,0)');
    c.fillStyle = s; c.fillRect(0, 0, 512, 512);
    const r = random(4);
    for (const [x, y, k] of [[110, 130, 1], [300, 80, 0.7], [430, 190, 0.85], [60, 250, 0.6]]) for (let i = 0; i < 16; i++) {
      const a = c.createRadialGradient(0, 0, 0, 0, 0, 1);
      a.addColorStop(0, 'rgba(255,255,255,.55)'); a.addColorStop(1, 'rgba(255,255,255,0)');
      c.save(); c.translate(x + (r() - 0.5) * 120 * k, y + (r() - 0.5) * 22 * k); c.scale((22 + r() * 26) * k, (11 + r() * 12) * k);
      c.fillStyle = a; c.beginPath(); c.arc(0, 0, 1, 0, 7); c.fill(); c.restore();
    }
  });
  const ridge = (top, colour, wave, seed, extra) => canvasTexture(1024, 512, (c) => {
    const f = (x) => top + wave * (Math.sin(x * 0.008 + seed) + 0.5 * Math.sin(x * 0.021 + seed * 2.3) + 0.2 * Math.sin(x * 0.057 + seed));
    const q = c.createLinearGradient(0, top - wave, 0, 512);
    q.addColorStop(0, colour[0]); q.addColorStop(1, colour[1]);
    c.fillStyle = q;
    c.beginPath(); c.moveTo(0, 512);
    for (let x = 0; x <= 1024; x += 4) c.lineTo(x, f(x));
    c.lineTo(1024, 512); c.fill();
    extra?.(c, f);
  });
  const trees = (n, h, dark, seed) => (c, f) => {
    const r = random(seed);
    for (let i = 0; i < n; i++) {
      const x = r() * 1024; const y = f(x) + 6; const s = h * (0.6 + r() * 0.7);
      c.fillStyle = dark[i % dark.length];
      c.beginPath(); c.ellipse(x, y - s * 0.55, s * 0.3, s * 0.55, 0, 0, 7); c.fill();
    }
  };
  return [
    { map: sky, z: -14, w: 26, h: 20, y: 2.4 },
    { map: ridge(230, ['#8fa6cf', '#a9bbda'], 42, 1), z: -11, w: 24, h: 9, y: -1.7 },
    { map: ridge(215, ['#5f8f6f', '#83ab74'], 34, 3.4, trees(46, 26, ['#4c7b5d', '#578765'], 9)), z: -7.5, w: 17, h: 6.6, y: -2.1 },
    { map: ridge(205, ['#7fae4f', '#5f9140'], 24, 5.2, trees(20, 70, ['#33673f', '#3d7746', '#2d5c3a'], 31)), z: -4, w: 10, h: 4, y: -1.55 },
  ];
}
