// The scan as a file. Colours are baked into a picture, one small tile per mesh square, because
// Apple's viewer and most 3D programs ignore colours stored on corners.

import * as THREE from 'three';
import { clone } from 'three/addons/utils/SkeletonUtils.js';

function bakeRoom(chunks) {
  const list = [...chunks].filter((m) => m.geometry.drawRange.count > 0);
  const quads = list.reduce((s, m) => s + m.geometry.drawRange.count / 6, 0);
  if (!quads) return null;
  const T = 4;                                                   // pixels per square's side
  const across = Math.ceil(Math.sqrt(quads));
  const size = Math.min(4096, 2 ** Math.ceil(Math.log2(across * T)));
  const cols = Math.floor(size / T);
  const px = new Uint8ClampedArray(size * size * 4).fill(255);
  const position = new Float32Array(quads * 12);
  const normal = new Float32Array(quads * 12);
  const uv = new Float32Array(quads * 8);
  const index = new Uint32Array(quads * 6);
  let q = 0;
  for (const m of list) {
    const g = m.geometry;
    const P = g.attributes.position.array;
    const N = g.attributes.normal.array;
    const C = g.attributes.color.array;
    for (let i = 0; i < g.drawRange.count / 6; i++, q++) {
      const ox = (q % cols) * T;
      const oy = Math.floor(q / cols) * T;
      if (oy + T > size) break;
      for (let k = 0; k < 4; k++) {
        const s = i * 4 + k;
        const d = q * 4 + k;
        for (let a = 0; a < 3; a++) { position[d * 3 + a] = P[s * 3 + a]; normal[d * 3 + a] = N[s * 4 + a] / 127; }
        const x = k === 1 || k === 2 ? T - 0.75 : 0.75;
        const y = k >= 2 ? T - 0.75 : 0.75;
        uv[d * 2] = (ox + x) / size;
        uv[d * 2 + 1] = 1 - (oy + y) / size;
      }
      for (let y = 0; y < T; y++) for (let x = 0; x < T; x++) {
        const fx = x / (T - 1);
        const fy = y / (T - 1);
        const w = [(1 - fx) * (1 - fy), fx * (1 - fy), fx * fy, (1 - fx) * fy];
        const o = ((oy + y) * size + ox + x) * 4;
        for (let a = 0; a < 3; a++) px[o + a] = w.reduce((v, b, k) => v + b * C[(i * 4 + k) * 4 + a], 0);
      }
      index.set([q * 4, q * 4 + 1, q * 4 + 2, q * 4, q * 4 + 2, q * 4 + 3], q * 6);
    }
  }
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  canvas.getContext('2d').putImageData(new ImageData(px, size, size), 0, 0);
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(position, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(normal, 3));
  g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  g.setIndex(new THREE.BufferAttribute(index, 1));
  const mesh = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ map, roughness: 1, side: THREE.DoubleSide }));
  mesh.name = 'Room';
  return mesh;
}

/** Room plus items, centred on the floor. Leaves out things files can't hold (flames, soft shadows). */
export function assemble(stage, items) {
  const room = bakeRoom(stage.chunks.values());
  if (!room) return null;
  const root = new THREE.Group();
  root.name = 'Drape scan';
  root.add(room);
  for (const { group, id } of items) {
    const copy = clone(group);
    copy.name = id;
    group.updateWorldMatrix(true, false);
    group.matrixWorld.decompose(copy.position, copy.quaternion, copy.scale);
    const drop = [];
    copy.traverse((o) => {
      if (o.isPoints || o.userData.billboard || (o.material && (o.material.isShaderMaterial || !o.material.colorWrite))) drop.push(o);
      else if (o.material) { o.material = o.material.clone(); o.material.onBeforeCompile = () => {}; o.material.userData = {}; o.material.stencilWrite = false; }
      o.userData = {};
    });
    drop.forEach((o) => o.removeFromParent());
    root.add(copy);
  }
  const b = new THREE.Box3().setFromObject(room);
  const c = b.getCenter(new THREE.Vector3());
  root.position.set(-c.x, -b.min.y, -c.z);
  const scene = new THREE.Scene();
  scene.add(root);
  scene.updateMatrixWorld(true);
  return { scene, size: b.getSize(new THREE.Vector3()) };
}

export async function toGLB(scene) {
  const { GLTFExporter } = await import('three/addons/exporters/GLTFExporter.js');
  const data = await new GLTFExporter().parseAsync(scene, { binary: true, onlyVisible: true });
  return new Blob([data], { type: 'model/gltf-binary' });
}

/** Shrunk to sit on a table, for Apple's AR viewer. */
export async function toUSDZ(scene, size) {
  const { USDZExporter } = await import('three/addons/exporters/USDZExporter.js');
  const k = 0.45 / Math.max(size.x, size.z, 0.1);
  scene.children[0].scale.setScalar(k);
  scene.children[0].position.multiplyScalar(k);
  scene.updateMatrixWorld(true);
  const data = await new USDZExporter().parseAsync(scene, { quickLookCompatible: true });
  return new Blob([data], { type: 'model/vnd.usdz+zip' });
}
