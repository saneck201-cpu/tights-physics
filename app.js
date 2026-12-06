// Tights Physics — XPBD-ткань с разрывами и стрелками + мягкие ноги.
// Всё в метрах. Ось Y вверх, перед ноги смотрит в +Z.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

// ======================================================================
// Параметры
// ======================================================================
const DT = 1 / 60;
let SUB = 10;                   // сабстепы XPBD за кадр (подстраивается под устройство)
const GRAVITY = -9.8;

// Нога
const LEG_Y0 = -0.02, LEG_Y1 = 0.95;
const NY = 120, NA = 64;        // сетка поверхности ноги (по высоте × по кругу)
const SKIN_K = 900;             // упругость мягких тканей (≈5 Гц колебания)
const SKIN_C = 10;              // демпфирование (низкое, чтобы был «джиггл»)
const PRESS_K = 0.6;            // давление колготок → вмятина
const DENT_MIN = -0.012, DENT_MAX = 0.03;

// Колготки
const NU = 40, NV = 76;         // частицы по кругу × по высоте
const CL_Y0 = 0.015, CL_Y1 = 0.80;
const MARGIN = 0.0022;          // толщина ткани / зазор до кожи
const FRICTION = 0.6;
const FIT_COURSE = 0.9;         // предрастяжение поперёк (колготки меньше ноги)
const FIT_BAND = 0.82;          // резинка сверху — туже
const FIT_WALE = 0.97;

// Типы связей
const T_COURSE = 0, T_WALE = 1, T_SHEAR = 2, T_BENDC = 3, T_BENDW = 4;
// XPBD: compliance при нулевой деформации; нелинейность: α = α0 / (1 + K·ε²)
// (нейлон сначала тянется легко, потом резко «упирается»)
const ALPHA0 = [1e-5, 4e-6, 4e-5, 3e-4, 3e-4];
const ALPHA_COMP = [1e-4, 1e-4, 1e-4, 3e-4, 3e-4]; // на сжатие почти не сопротивляется → складки
const KNL = [300, 300, 50, 0, 0];

// ======================================================================
// Форма ноги
// ======================================================================
const KEYS = [
  [-0.02, 0.034], [0.03, 0.034], [0.10, 0.038], [0.20, 0.049], [0.28, 0.053],
  [0.37, 0.046], [0.45, 0.045], [0.50, 0.047], [0.58, 0.054], [0.70, 0.065],
  [0.82, 0.075], [0.95, 0.084],
];
function baseR(y) {
  const n = KEYS.length;
  if (y <= KEYS[0][0]) return KEYS[0][1];
  if (y >= KEYS[n - 1][0]) return KEYS[n - 1][1];
  let k = 0;
  while (k < n - 2 && y > KEYS[k + 1][0]) k++;
  const t = (y - KEYS[k][0]) / (KEYS[k + 1][0] - KEYS[k][0]);
  const p0 = KEYS[Math.max(k - 1, 0)][1], p1 = KEYS[k][1], p2 = KEYS[k + 1][1], p3 = KEYS[Math.min(k + 2, n - 1)][1];
  const t2 = t * t, t3 = t2 * t;
  return 0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3);
}
const gauss = (y, m, s) => Math.exp(-(((y - m) / s) ** 2));
const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

function legShapeR(y, th) {
  let r = baseR(y);
  const c = Math.cos(th), s = Math.sin(th);
  r /= Math.sqrt((s / 1.05) ** 2 + (c / 0.95) ** 2);          // слегка овальное сечение
  const back = Math.max(0, -c), front = Math.max(0, c);
  r *= 1 + 0.16 * gauss(y, 0.27, 0.09) * back ** 1.5;         // икра
  r *= 1 + 0.07 * gauss(y, 0.47, 0.03) * front * front;       // колено
  r *= 1 - 0.04 * gauss(y, 0.17, 0.12) * front * front;       // плоская голень
  return r;
}
const legCX = (y, side) => side * (0.082 + 0.022 * smooth(0.45, 0.95, y));
const legCZ = (y) => 0.006 * gauss(y, 0.47, 0.06) - 0.012 * smooth(0.7, 0.95, y);

// ======================================================================
// Мягкая нога: поверхность = R0(y,θ) − вмятина(y,θ), вмятина — сетка осцилляторов
// ======================================================================
class Leg {
  constructor(side, material) {
    this.side = side;
    const N = NY * NA;
    this.cx = new Float32Array(NY); this.cz = new Float32Array(NY);
    this.R0 = new Float32Array(N); this.surf = new Float32Array(N);
    this.dent = new Float32Array(N); this.vel = new Float32Array(N);
    this.force = new Float32Array(N); this.wsum = new Float32Array(N);
    this.grab = new Float32Array(N); this.tmp = new Float32Array(N);
    for (let yi = 0; yi < NY; yi++) {
      const y = LEG_Y0 + (LEG_Y1 - LEG_Y0) * yi / (NY - 1);
      this.cx[yi] = legCX(y, side); this.cz[yi] = legCZ(y);
      for (let ai = 0; ai < NA; ai++) this.R0[yi * NA + ai] = legShapeR(y, ai / NA * Math.PI * 2);
    }
    this.surf.set(this.R0);

    // меш (шов продублирован для нормалей)
    const vc = NY * (NA + 1);
    this.positions = new Float32Array(vc * 3);
    const idx = [];
    for (let yi = 0; yi < NY - 1; yi++) for (let ai = 0; ai < NA; ai++) {
      const a = yi * (NA + 1) + ai, b = a + 1, c = b + NA + 1, d = a + NA + 1;
      idx.push(a, b, c, a, c, d);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(this.positions, 3));
    g.setIndex(idx);
    this.geometry = g;
    this.updateMesh();
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(side * 0.1, 0.45, 0), 0.7);
    this.mesh = new THREE.Mesh(g, material);
    this.mesh.castShadow = true; this.mesh.receiveShadow = true;
    this.mesh.userData.leg = this;
  }

  // Найти точку поверхности под (px,py,pz). Результат в полях q*.
  surfaceAt(px, py, pz) {
    let fy = (py - LEG_Y0) / (LEG_Y1 - LEG_Y0) * (NY - 1);
    if (fy < 0) fy = 0; else if (fy > NY - 1.001) fy = NY - 1.001;
    const y0 = fy | 0, ty = fy - y0;
    const cx = this.cx[y0] + (this.cx[y0 + 1] - this.cx[y0]) * ty;
    const cz = this.cz[y0] + (this.cz[y0 + 1] - this.cz[y0]) * ty;
    const dx = px - cx, dz = pz - cz;
    let fa = Math.atan2(dx, dz) / (Math.PI * 2) * NA;
    if (fa < 0) fa += NA;
    let a0 = fa | 0; const ta = fa - a0; a0 %= NA; const a1 = (a0 + 1) % NA;
    const s = this.surf, r0 = y0 * NA, r1 = r0 + NA;
    const r = (s[r0 + a0] * (1 - ta) + s[r0 + a1] * ta) * (1 - ty) + (s[r1 + a0] * (1 - ta) + s[r1 + a1] * ta) * ty;
    this.qcx = cx; this.qcz = cz; this.qdx = dx; this.qdz = dz; this.qr = r; this.qfy = fy; this.qfa = fa;
  }

  splat(fy, fa, value, arr, wArr) {
    const y0 = fy | 0, ty = fy - y0; let a0 = fa | 0; const ta = fa - a0; a0 %= NA; const a1 = (a0 + 1) % NA;
    const r0 = y0 * NA, r1 = Math.min(y0 + 1, NY - 1) * NA;
    const w00 = (1 - ty) * (1 - ta), w01 = (1 - ty) * ta, w10 = ty * (1 - ta), w11 = ty * ta;
    arr[r0 + a0] += value * w00; arr[r0 + a1] += value * w01; arr[r1 + a0] += value * w10; arr[r1 + a1] += value * w11;
    if (wArr) { wArr[r0 + a0] += w00; wArr[r0 + a1] += w01; wArr[r1 + a0] += w10; wArr[r1 + a1] += w11; }
  }

  // палец давит в точку (fy,fa) на глубину depth
  press(fy, fa, depth) {
    const RAD = 3.2;
    const yc = Math.round(fy), ac = Math.round(fa);
    for (let dy = -6; dy <= 6; dy++) for (let da = -6; da <= 6; da++) {
      const yi = yc + dy; if (yi < 0 || yi >= NY) continue;
      const ai = ((ac + da) % NA + NA) % NA;
      const d2 = (yi - fy) ** 2 + (ac + da - fa) ** 2;
      const g = Math.exp(-d2 / (2 * RAD * RAD));
      if (g < 0.02) continue;
      const c = yi * NA + ai;
      this.grab[c] += 3000 * (depth * g - this.dent[c]) * g;
    }
  }

  step(dt) {
    const N = NY * NA, d = this.dent, v = this.vel;
    for (let c = 0; c < N; c++) {
      const F = this.force[c] / Math.max(this.wsum[c], 1);
      const acc = F + this.grab[c] - SKIN_K * d[c] - SKIN_C * v[c];
      v[c] += acc * dt;
      d[c] += v[c] * dt;
      if (d[c] < DENT_MIN) { d[c] = DENT_MIN; v[c] = 0; } else if (d[c] > DENT_MAX) { d[c] = DENT_MAX; v[c] = 0; }
    }
    // диффузия: мягкие ткани тянут соседей
    const t = this.tmp;
    for (let yi = 0; yi < NY; yi++) for (let ai = 0; ai < NA; ai++) {
      const c = yi * NA + ai;
      const up = yi < NY - 1 ? d[c + NA] : d[c], dn = yi > 0 ? d[c - NA] : d[c];
      const l = d[yi * NA + (ai + NA - 1) % NA], r = d[yi * NA + (ai + 1) % NA];
      t[c] = d[c] + 0.12 * (up + dn + l + r - 4 * d[c]);
    }
    d.set(t);
    for (let c = 0; c < N; c++) this.surf[c] = this.R0[c] - d[c];
    this.force.fill(0); this.wsum.fill(0); this.grab.fill(0);
  }

  updateMesh() {
    const p = this.positions;
    for (let yi = 0; yi < NY; yi++) {
      const y = LEG_Y0 + (LEG_Y1 - LEG_Y0) * yi / (NY - 1);
      for (let ai = 0; ai <= NA; ai++) {
        const th = ai / NA * Math.PI * 2, r = this.surf[yi * NA + (ai % NA)];
        const k = (yi * (NA + 1) + ai) * 3;
        p[k] = this.cx[yi] + Math.sin(th) * r; p[k + 1] = y; p[k + 2] = this.cz[yi] + Math.cos(th) * r;
      }
    }
    const g = this.geometry;
    g.attributes.position.needsUpdate = true;
    g.computeVertexNormals();
    const n = g.attributes.normal.array; // склеить нормали на шве
    for (let yi = 0; yi < NY; yi++) {
      const a = yi * (NA + 1) * 3, b = (yi * (NA + 1) + NA) * 3;
      for (let q = 0; q < 3; q++) { const m = (n[a + q] + n[b + q]) * 0.5; n[a + q] = m; n[b + q] = m; }
    }
  }
}

// ======================================================================
// Колготки: трубка из частиц, XPBD, разрывы и стрелки
// ======================================================================
const id = (i, j) => j * NU + ((i % NU) + NU) % NU;
const reinforced = (j) => j <= 2 || j >= NV - 5;

class Tights {
  constructor(leg, material) {
    this.leg = leg;
    const n = NU * NV;
    this.n = n;
    this.pos = new Float32Array(n * 3); this.prev = new Float32Array(n * 3); this.vel = new Float32Array(n * 3);
    this.invMass = new Float32Array(n); this.grabbed = new Uint8Array(n); this.contact = new Uint8Array(n);
    this.courseStrain = new Float32Array(n); this.stretch = new Float32Array(n);
    this.grabTarget = new Float32Array(n * 3); this.grabPrev = new Float32Array(n * 3);

    for (let j = 0; j < NV; j++) {
      const y = CL_Y0 + (CL_Y1 - CL_Y0) * j / (NV - 1);
      for (let i = 0; i < NU; i++) {
        const th = i / NU * Math.PI * 2, k = id(i, j);
        const fy = Math.min(NY - 1.001, (y - LEG_Y0) / (LEG_Y1 - LEG_Y0) * (NY - 1));
        const y0 = fy | 0, ty = fy - y0;
        const cx = leg.cx[y0] * (1 - ty) + leg.cx[y0 + 1] * ty, cz = leg.cz[y0] * (1 - ty) + leg.cz[y0 + 1] * ty;
        const r = legShapeR(y, th) + MARGIN;
        this.pos[k * 3] = cx + Math.sin(th) * r; this.pos[k * 3 + 1] = y; this.pos[k * 3 + 2] = cz + Math.cos(th) * r;
        this.invMass[k] = (j === 0 || j === NV - 1) ? 0 : 1;
      }
    }
    this.prev.set(this.pos);

    // --- связи
    const ea = [], eb = [], rest = [], type = [], thr = [], ei = [], ej = [];
    const P = this.pos;
    const dist = (a, b) => Math.hypot(P[a * 3] - P[b * 3], P[a * 3 + 1] - P[b * 3 + 1], P[a * 3 + 2] - P[b * 3 + 2]);
    const add = (a, b, t, fit, th, i, j) => { ea.push(a); eb.push(b); rest.push(dist(a, b) * fit); type.push(t); thr.push(th); ei.push(i); ej.push(j); return ea.length - 1; };
    const rnd = () => Math.random();
    this.courseIdx = new Int32Array(n).fill(-1); this.waleIdx = new Int32Array(n).fill(-1);
    this.cbIdx = new Int32Array(n).fill(-1); this.wbIdx = new Int32Array(n).fill(-1);
    this.shA = new Int32Array(n).fill(-1); this.shB = new Int32Array(n).fill(-1);
    for (let j = 0; j < NV; j++) for (let i = 0; i < NU; i++) {
      const k = id(i, j), rf = reinforced(j) ? 3 : 1;
      const fitC = j >= NV - 4 ? FIT_BAND : FIT_COURSE;
      this.courseIdx[k] = add(k, id(i + 1, j), T_COURSE, fitC, (0.9 + 0.5 * rnd()) * rf, i, j);
      if (j < NV - 1) {
        this.waleIdx[k] = add(k, id(i, j + 1), T_WALE, FIT_WALE, (1.3 + 0.5 * rnd()) * rf, i, j);
        this.shA[k] = add(k, id(i + 1, j + 1), T_SHEAR, 0.935, Infinity, i, j);
        this.shB[k] = add(id(i + 1, j), id(i, j + 1), T_SHEAR, 0.935, Infinity, i, j);
      }
      if (j < NV - 2) this.wbIdx[k] = add(k, id(i, j + 2), T_BENDW, FIT_WALE, Infinity, i, j);
    }
    const E = ea.length;
    this.E = E;
    this.ea = Int32Array.from(ea); this.eb = Int32Array.from(eb); this.rest = Float32Array.from(rest);
    this.type = Uint8Array.from(type); this.thr = Float32Array.from(thr);
    this.ei = Int16Array.from(ei); this.ej = Int16Array.from(ej);
    this.alive = new Uint8Array(E).fill(1);
    this.a0 = Float32Array.from(type, t => ALPHA0[t]);
    this.knl = Float32Array.from(type, t => KNL[t]);
    this.ac = Float32Array.from(type, t => ALPHA_COMP[t]);
    this.torn = new Uint8Array(n);
    this.fronts = [];
    this.tearMul = 1;
    this.brokenCount = 0;

    // --- меш
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(this.pos, 3));
    g.setAttribute('aStretch', new THREE.BufferAttribute(this.stretch, 1));
    g.setIndex(new THREE.BufferAttribute(new Uint32Array(n * 6), 1));
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(leg.side * 0.1, 0.45, 0), 0.9);
    this.geometry = g;
    this.dirty = true;
    this.rebuildIndex();
    this.mesh = new THREE.Mesh(g, material);
    this.mesh.renderOrder = 2;
    this.mesh.userData.tights = this;
  }

  rebuildIndex() {
    const ix = this.geometry.index.array; let c = 0;
    for (let j = 0; j < NV - 1; j++) for (let i = 0; i < NU; i++) {
      if (this.torn[id(i, j)]) continue;
      const a = id(i, j), b = id(i + 1, j), cc = id(i + 1, j + 1), d = id(i, j + 1);
      ix[c++] = a; ix[c++] = b; ix[c++] = cc; ix[c++] = a; ix[c++] = cc; ix[c++] = d;
    }
    this.geometry.setDrawRange(0, c);
    this.geometry.index.needsUpdate = true;
    this.dirty = false;
  }

  kill(e) { if (e >= 0) this.alive[e] = 0; }
  tearQuad(i, j) {
    if (j < 0 || j >= NV - 1) return;
    const q = id(i, j);
    if (this.torn[q]) return;
    this.torn[q] = 1; this.kill(this.shA[q]); this.kill(this.shB[q]);
    this.dirty = true;
  }

  breakEdge(e, spawn = 0.12) {
    if (e < 0 || !this.alive[e]) return;
    this.alive[e] = 0; this.brokenCount++;
    const i = this.ei[e], j = this.ej[e], t = this.type[e];
    if (t === T_COURSE) {
      this.kill(this.cbIdx[id(i - 1, j)]); this.kill(this.cbIdx[id(i, j)]);
      this.tearQuad(i, j); this.tearQuad(i, j - 1);
      if (spawn && !reinforced(j) && this.fronts.length < 8 && Math.random() < spawn) {
        const maxLen = 6 + (Math.random() * 30) | 0;
        this.fronts.push({ i, j, d: 1, idle: 0, len: 0, maxLen }, { i, j, d: -1, idle: 0, len: 0, maxLen: 6 + (Math.random() * 30) | 0 });
      }
    } else if (t === T_WALE) {
      if (j > 0) this.kill(this.wbIdx[id(i, j - 1)]);
      this.kill(this.wbIdx[id(i, j)]);
      this.tearQuad(i - 1, j); this.tearQuad(i, j);
    }
  }

  edgeStrain(e) {
    const a = this.ea[e] * 3, b = this.eb[e] * 3, P = this.pos;
    const dx = P[a] - P[b], dy = P[a + 1] - P[b + 1], dz = P[a + 2] - P[b + 2];
    return Math.sqrt(dx * dx + dy * dy + dz * dz) / this.rest[e] - 1;
  }

  // --- один сабстеп
  predict(h, alpha) {
    const P = this.pos, Q = this.prev, V = this.vel, G = this.grabTarget, GP = this.grabPrev;
    for (let k = 0; k < this.n; k++) {
      const k3 = k * 3;
      if (this.grabbed[k]) {
        Q[k3] = P[k3]; Q[k3 + 1] = P[k3 + 1]; Q[k3 + 2] = P[k3 + 2];
        P[k3] = GP[k3] + (G[k3] - GP[k3]) * alpha;
        P[k3 + 1] = GP[k3 + 1] + (G[k3 + 1] - GP[k3 + 1]) * alpha;
        P[k3 + 2] = GP[k3 + 2] + (G[k3 + 2] - GP[k3 + 2]) * alpha;
        continue;
      }
      if (this.invMass[k] === 0) continue;
      V[k3 + 1] += GRAVITY * h;
      Q[k3] = P[k3]; Q[k3 + 1] = P[k3 + 1]; Q[k3 + 2] = P[k3 + 2];
      P[k3] += V[k3] * h; P[k3 + 1] += V[k3 + 1] * h; P[k3 + 2] += V[k3 + 2] * h;
    }
  }

  solve(h) {
    const P = this.pos, W = this.invMass, G = this.grabbed, h2 = h * h, tm = this.tearMul;
    const ea = this.ea, eb = this.eb, rest = this.rest, alive = this.alive, thr = this.thr, a0 = this.a0, knl = this.knl, ac = this.ac, E = this.E;
    for (let e = 0; e < E; e++) {
      if (!alive[e]) continue;
      const A = ea[e], B = eb[e];
      const wa = G[A] ? 0 : W[A], wb = G[B] ? 0 : W[B];
      const w = wa + wb;
      const a = A * 3, b = B * 3;
      const dx = P[a] - P[b], dy = P[a + 1] - P[b + 1], dz = P[a + 2] - P[b + 2];
      const len = Math.sqrt(dx * dx + dy * dy + dz * dz);
      if (len < 1e-9) continue;
      const C = len - rest[e], s = C / rest[e];
      if (s > thr[e] * tm) { this.breakEdge(e); continue; }
      if (w === 0) continue;
      const alphaC = C < 0 ? ac[e] : a0[e] / (1 + knl[e] * s * s);
      const dl = -C / (w + alphaC / h2) / len;
      P[a] += wa * dl * dx; P[a + 1] += wa * dl * dy; P[a + 2] += wa * dl * dz;
      P[b] -= wb * dl * dx; P[b + 1] -= wb * dl * dy; P[b + 2] -= wb * dl * dz;
    }
  }

  collide() {
    const P = this.pos, Q = this.prev, L = this.leg;
    for (let k = 0; k < this.n; k++) {
      this.contact[k] = 0;
      if (this.invMass[k] === 0 || this.grabbed[k]) continue;
      const k3 = k * 3;
      L.surfaceAt(P[k3], P[k3 + 1], P[k3 + 2]);
      const dist = Math.sqrt(L.qdx * L.qdx + L.qdz * L.qdz), R = L.qr + MARGIN;
      if (dist < R) {
        const nx = L.qdx / dist, nz = L.qdz / dist;
        P[k3] = L.qcx + nx * R; P[k3 + 2] = L.qcz + nz * R;
        // трение о кожу
        const dpx = P[k3] - Q[k3], dpy = P[k3 + 1] - Q[k3 + 1], dpz = P[k3 + 2] - Q[k3 + 2];
        const dn = dpx * nx + dpz * nz;
        P[k3] -= FRICTION * (dpx - dn * nx); P[k3 + 1] -= FRICTION * dpy; P[k3 + 2] -= FRICTION * (dpz - dn * nz);
        this.contact[k] = 1;
      } else if (dist < R + 0.0015) this.contact[k] = 1;
    }
  }

  updateVel(h) {
    const P = this.pos, Q = this.prev, V = this.vel, inv = 1 / h;
    for (let i = 0; i < this.n * 3; i++) V[i] = (P[i] - Q[i]) * inv * 0.9995;
  }

  // --- стрелки: разрыв бежит вдоль петельного столбика, пока ткань натянута
  runs() {
    const out = [];
    for (const f of this.fronts) {
      const nj = f.j + f.d;
      if (nj < 0 || nj >= NV || reinforced(nj)) continue;
      const e = this.courseIdx[id(f.i, nj)];
      if (!this.alive[e]) { f.j = nj; out.push(f); continue; }
      const s = this.edgeStrain(e);
      if (s > 0.03) {
        const p = Math.min(0.3, 0.08 * (s / 0.1) ** 2);
        if (Math.random() < p) { this.breakEdge(e, 0); f.j = nj; f.idle = 0; }
        if (Math.random() < 0.006) continue; // стрелка сама останавливается
        if (++f.len > f.maxLen) continue;
        out.push(f);
      } else if (++f.idle < 900) out.push(f);
    }
    this.fronts = out;
  }

  // деформация для шейдера + давление на кожу
  postStep() {
    const n = this.n, cs = this.courseStrain, st = this.stretch, L = this.leg, P = this.pos;
    for (let j = 0; j < NV; j++) for (let i = 0; i < NU; i++) {
      const k = id(i, j);
      let sc = 0, nc = 0, sw = 0, nw = 0, e;
      e = this.courseIdx[k]; if (this.alive[e]) { sc += this.edgeStrain(e); nc++; }
      e = this.courseIdx[id(i - 1, j)]; if (this.alive[e]) { sc += this.edgeStrain(e); nc++; }
      e = this.waleIdx[k]; if (e >= 0 && this.alive[e]) { sw += this.edgeStrain(e); nw++; }
      if (j > 0) { e = this.waleIdx[id(i, j - 1)]; if (this.alive[e]) { sw += this.edgeStrain(e); nw++; } }
      sc = nc ? sc / nc : 0; sw = nw ? sw / nw : 0;
      cs[k] = sc;
      st[k] = Math.max(0, (1 + Math.max(sc, 0)) * (1 + Math.max(sw, 0)) - 1);
    }
    for (let k = 0; k < n; k++) {
      if (!this.contact[k] || cs[k] <= 0) continue;
      const k3 = k * 3;
      L.surfaceAt(P[k3], P[k3 + 1], P[k3 + 2]);
      L.splat(L.qfy, L.qfa, PRESS_K * cs[k] / L.qr, L.force, L.wsum);
    }
    this.geometry.attributes.position.needsUpdate = true;
    this.geometry.attributes.aStretch.needsUpdate = true;
    if (this.dirty) this.rebuildIndex();
    this.geometry.computeVertexNormals();
  }

  // --- взаимодействие
  pinch(point, radius) {
    const P = this.pos, list = [];
    let best = -1, bd = Infinity;
    for (let k = 0; k < this.n; k++) {
      if (this.invMass[k] === 0) continue;
      const k3 = k * 3;
      const d = Math.hypot(P[k3] - point.x, P[k3 + 1] - point.y, P[k3 + 2] - point.z);
      if (d < bd) { bd = d; best = k; }
      if (d < radius) list.push(k);
    }
    if (!list.length && best >= 0) list.push(best);
    this.grabList = list;
    this.grabOffsets = list.map(k => [P[k * 3] - point.x, P[k * 3 + 1] - point.y, P[k * 3 + 2] - point.z]);
    for (const k of list) this.grabbed[k] = 1;
    this.setGrabTarget(point, true);
  }
  setGrabTarget(point, snap = false) {
    if (!this.grabList) return;
    this.grabPrev.set(this.grabTarget);
    this.grabList.forEach((k, m) => {
      const o = this.grabOffsets[m], k3 = k * 3;
      this.grabTarget[k3] = point.x + o[0]; this.grabTarget[k3 + 1] = point.y + o[1]; this.grabTarget[k3 + 2] = point.z + o[2];
      if (snap) { this.grabPrev[k3] = this.grabTarget[k3]; this.grabPrev[k3 + 1] = this.grabTarget[k3 + 1]; this.grabPrev[k3 + 2] = this.grabTarget[k3 + 2]; }
    });
  }
  settleGrab() { this.grabPrev.set(this.grabTarget); }
  release() {
    if (!this.grabList) return;
    for (const k of this.grabList) this.grabbed[k] = 0;
    this.grabList = null;
  }

  scratch(point, radius) {
    const P = this.pos;
    for (let k = 0; k < this.n; k++) {
      const k3 = k * 3;
      if (Math.hypot(P[k3] - point.x, P[k3 + 1] - point.y, P[k3 + 2] - point.z) > radius) continue;
      const i = k % NU, j = (k / NU) | 0;
      if (reinforced(j)) continue;
      this.breakEdge(this.courseIdx[k], 0.5);
      if (Math.random() < 0.5) this.breakEdge(this.courseIdx[id(i - 1, j)], 0.5);
      if (Math.random() < 0.3 && j < NV - 1) this.breakEdge(this.waleIdx[k], 0);
    }
  }
}

// ======================================================================
// Шейдер колготок: плотность по закону Бера + утоньшение при растяжении
// ======================================================================
function makeTightsMaterial() {
  return new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, side: THREE.DoubleSide,
    uniforms: {
      uColor: { value: new THREE.Color(0x141418) },
      uDensity: { value: 0.5 },
      uKey: { value: new THREE.Vector3(0.5, 0.8, 0.6).normalize() },
      uFill: { value: new THREE.Vector3(-0.6, 0.3, -0.4).normalize() },
    },
    vertexShader: /* glsl */`
      attribute float aStretch;
      varying vec3 vN; varying vec3 vW; varying float vS;
      void main() {
        vN = normalize(normal);
        vec4 w = modelMatrix * vec4(position, 1.0);
        vW = w.xyz; vS = aStretch;
        gl_Position = projectionMatrix * viewMatrix * w;
      }`,
    fragmentShader: /* glsl */`
      uniform vec3 uColor; uniform float uDensity; uniform vec3 uKey; uniform vec3 uFill;
      varying vec3 vN; varying vec3 vW; varying float vS;
      void main() {
        vec3 N = normalize(vN);
        if (!gl_FrontFacing) N = -N;
        vec3 V = normalize(cameraPosition - vW);
        float ndv = clamp(abs(dot(N, V)), 0.06, 1.0);
        // растянутая ткань: нити расходятся → прозрачнее
        float dens = uDensity / (1.0 + 2.6 * vS);
        // под углом взгляд проходит через больше нитей → темнее по краям
        float a = 1.0 - pow(1.0 - dens, 1.0 / ndv);
        float diff = 0.35 + 0.65 * max(dot(N, uKey), 0.0) + 0.2 * max(dot(N, uFill), 0.0);
        vec3 H = normalize(uKey + V);
        float sheen = pow(max(dot(N, H), 0.0), 18.0) * 0.28 + pow(1.0 - ndv, 3.0) * 0.06;
        vec3 col = uColor * diff + vec3(sheen);
        gl_FragColor = vec4(col, clamp(a + sheen * 0.5, 0.0, 0.98));
        #include <colorspace_fragment>
      }`,
  });
}

// ======================================================================
// Сцена
// ======================================================================
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x1b1c22);
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.55;

const camera = new THREE.PerspectiveCamera(35, innerWidth / innerHeight, 0.02, 20);
camera.position.set(0.7, 0.55, 1.95);

const key = new THREE.DirectionalLight(0xfff1e6, 2.2);
key.position.set(1.2, 2.0, 1.5);
key.castShadow = true;
key.shadow.mapSize.set(1024, 1024);
Object.assign(key.shadow.camera, { left: -0.6, right: 0.6, top: 1.2, bottom: -0.2, near: 0.5, far: 5 });
key.shadow.bias = -0.0005;
scene.add(key);
scene.add(new THREE.HemisphereLight(0xdde4ff, 0x2a2420, 0.5));

const floor = new THREE.Mesh(new THREE.CircleGeometry(1.4, 64), new THREE.MeshStandardMaterial({ color: 0x2a2b33, roughness: 0.95 }));
floor.rotation.x = -Math.PI / 2; floor.position.y = -0.075; floor.receiveShadow = true;
scene.add(floor);

const skinMat = new THREE.MeshPhysicalMaterial({ color: 0xf0c4ab, roughness: 0.55, sheen: 0.4, sheenColor: new THREE.Color(0xffc9b5), sheenRoughness: 0.6 });
const footMat = new THREE.MeshStandardMaterial({ color: 0x222226, roughness: 0.6 });
const shortsMat = new THREE.MeshStandardMaterial({ color: 0x2b3550, roughness: 0.9 });
const tightsMat = makeTightsMaterial();

const legs = [new Leg(-1, skinMat), new Leg(1, skinMat)];
legs.forEach(l => scene.add(l.mesh));

// стопы (статичные, «под колготками») и шорты
for (const L of legs) {
  const cx = L.cx[0], cz = L.cz[0];
  const sole = new THREE.Mesh(new THREE.SphereGeometry(1, 32, 16), footMat);
  sole.scale.set(0.036, 0.028, 0.115); sole.position.set(cx, -0.045, cz + 0.045);
  const heel = new THREE.Mesh(new THREE.SphereGeometry(0.037, 24, 16), footMat);
  heel.position.set(cx, -0.035, cz - 0.012);
  const ankle = new THREE.Mesh(new THREE.CylinderGeometry(0.0345, 0.037, 0.065, 32), footMat);
  ankle.position.set(cx, -0.01, cz);
  for (const m of [sole, heel, ankle]) { m.castShadow = true; scene.add(m); }

  // штанина шорт по форме бедра
  const y0 = 0.74, rows = 12, segs = 48, verts = [], idx = [];
  for (let r = 0; r <= rows; r++) {
    const y = y0 + (LEG_Y1 + 0.02 - y0) * r / rows;
    for (let s = 0; s <= segs; s++) {
      const th = s / segs * Math.PI * 2, rad = legShapeR(y, th) + 0.007 + (r === 0 ? 0.002 : 0);
      verts.push(legCX(y, L.side) + Math.sin(th) * rad, y, legCZ(y) + Math.cos(th) * rad);
    }
  }
  for (let r = 0; r < rows; r++) for (let s = 0; s < segs; s++) {
    const a = r * (segs + 1) + s, b = a + 1, c = b + segs + 1, d = a + segs + 1;
    idx.push(a, b, c, a, c, d);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3)); g.setIndex(idx); g.computeVertexNormals();
  const sh = new THREE.Mesh(g, shortsMat); sh.castShadow = true; scene.add(sh);
}
const pelvis = new THREE.Mesh(new THREE.SphereGeometry(1, 48, 24), shortsMat);
pelvis.scale.set(0.2, 0.13, 0.135); pelvis.position.set(0, 0.95, -0.008); pelvis.castShadow = true;
scene.add(pelvis);

let tights = [];
function newTights() {
  for (const t of tights) scene.remove(t.mesh);
  tights = legs.map(L => new Tights(L, tightsMat));
  tights.forEach(t => { t.tearMul = settings.strength; scene.add(t.mesh); });
  for (const L of legs) { L.dent.fill(0); L.vel.fill(0); }
}

// ======================================================================
// UI
// ======================================================================
const COLORS = [
  { name: 'чёрные', c: 0x141418, foot: 0x1c1c20 },
  { name: 'телесные', c: 0xc69276, foot: 0xc99a82 },
  { name: 'серые', c: 0x55575f, foot: 0x6a6b72 },
  { name: 'белые', c: 0xecebea, foot: 0xe6e2df },
];
const settings = { mode: 'pull', denier: 40, strength: 1, color: 0 };
function applyLook() {
  const dens = 1 - Math.exp(-settings.denier / 32);
  tightsMat.uniforms.uDensity.value = dens;
  const col = COLORS[settings.color];
  tightsMat.uniforms.uColor.value.setHex(col.c);
  footMat.color.setHex(col.foot).lerp(new THREE.Color(0xf0c4ab), (1 - dens) * 0.15);
}
document.querySelectorAll('.modes button').forEach(b => b.onclick = () => {
  settings.mode = b.dataset.mode;
  document.querySelectorAll('.modes button').forEach(x => x.classList.toggle('on', x === b));
});
const den = document.getElementById('den'), str = document.getElementById('str');
den.oninput = () => { settings.denier = +den.value; document.getElementById('denv').textContent = den.value; applyLook(); };
str.oninput = () => { settings.strength = +str.value; document.getElementById('strv').textContent = (+str.value).toFixed(1); tights.forEach(t => t.tearMul = settings.strength); };
const colorsEl = document.getElementById('colors');
COLORS.forEach((c, i) => {
  const s = document.createElement('div');
  s.className = 'sw' + (i === 0 ? ' on' : ''); s.title = c.name;
  s.style.background = '#' + c.c.toString(16).padStart(6, '0');
  s.onclick = () => { settings.color = i; colorsEl.querySelectorAll('.sw').forEach(x => x.classList.toggle('on', x === s)); applyLook(); };
  colorsEl.appendChild(s);
});
document.getElementById('reset').onclick = newTights;
const ui = document.getElementById('ui'), toggle = document.getElementById('toggle');
toggle.onclick = () => { ui.classList.toggle('collapsed'); toggle.textContent = ui.classList.contains('collapsed') ? '▸' : '▾'; };
if (innerWidth < 600) toggle.onclick();

// ======================================================================
// Ввод
// ======================================================================
const raycaster = new THREE.Raycaster();
const ndc = new THREE.Vector2();
const dragPlane = new THREE.Plane();
const tmpV = new THREE.Vector3();
let action = null; // { kind:'pull', t } | { kind:'scratch' } | { kind:'press', leg, point }

function pick(e) {
  const r = renderer.domElement.getBoundingClientRect();
  ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  raycaster.setFromCamera(ndc, camera);
  const hits = raycaster.intersectObjects([...tights.map(t => t.mesh), ...legs.map(l => l.mesh)], false);
  return hits[0] || null;
}
function legFor(point) { return point.x < 0 ? legs[0] : legs[1]; }

renderer.domElement.addEventListener('pointerdown', (e) => {
  if (e.button !== 0) return;
  const hit = pick(e);
  if (!hit) return;
  controls.enabled = false;
  renderer.domElement.setPointerCapture(e.pointerId);
  const t = hit.object.userData.tights;
  if (settings.mode === 'pull' && t) {
    t.pinch(hit.point, 0.016);
    dragPlane.setFromNormalAndCoplanarPoint(camera.getWorldDirection(tmpV).clone(), hit.point);
    action = { kind: 'pull', t };
  } else if (settings.mode === 'scratch') {
    if (t) t.scratch(hit.point, 0.008);
    action = { kind: 'scratch' };
  } else {
    action = { kind: 'press', leg: legFor(hit.point), point: hit.point.clone() };
  }
});
renderer.domElement.addEventListener('pointermove', (e) => {
  if (!action) return;
  if (action.kind === 'pull') {
    const r = renderer.domElement.getBoundingClientRect();
    ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    raycaster.setFromCamera(ndc, camera);
    if (raycaster.ray.intersectPlane(dragPlane, tmpV)) action.target = tmpV.clone();
  } else {
    const hit = pick(e);
    if (!hit) return;
    if (action.kind === 'scratch') { const t = hit.object.userData.tights; if (t) t.scratch(hit.point, 0.008); }
    else { action.leg = legFor(hit.point); action.point = hit.point.clone(); }
  }
});
function endAction() {
  if (action && action.kind === 'pull') action.t.release();
  action = null; controls.enabled = true;
}
renderer.domElement.addEventListener('pointerup', endAction);
renderer.domElement.addEventListener('pointercancel', endAction);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0.45, 0);
controls.enableDamping = true;
controls.minDistance = 0.35; controls.maxDistance = 3;
controls.maxPolarAngle = Math.PI * 0.62;
controls.update();

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});

// ======================================================================
// Цикл
// ======================================================================
const stats = document.getElementById('stats');
let frames = 0, acc = 0, last = performance.now();

function step() {
  if (action && action.kind === 'pull') {
    if (action.target) { action.t.setGrabTarget(action.target); action.target = null; }
    else action.t.settleGrab();
  }
  if (action && action.kind === 'press') {
    const L = action.leg; L.surfaceAt(action.point.x, action.point.y, action.point.z);
    L.press(L.qfy, L.qfa, 0.016);
  }
  const h = DT / SUB;
  for (let s = 0; s < SUB; s++) {
    const alpha = (s + 1) / SUB;
    for (const t of tights) { t.predict(h, alpha); t.solve(h); t.collide(); t.updateVel(h); }
  }
  for (const t of tights) { t.runs(); t.postStep(); }
  for (const L of legs) { L.step(DT); L.updateMesh(); }
}

function loop(now) {
  const t0 = performance.now();
  step();
  const simMs = performance.now() - t0;
  controls.update();
  renderer.render(scene, camera);
  frames++; acc += simMs;
  if (now - last > 1000) {
    const broken = tights.reduce((a, t) => a + t.brokenCount, 0);
    const runs = tights.reduce((a, t) => a + t.fronts.length, 0);
    const ms = acc / frames;
    // слабое устройство → меньше сабстепов (ткань чуть мягче, но плавно)
    if (ms > 12 && SUB > 5) SUB--; else if (ms < 5 && SUB < 10) SUB++;
    stats.textContent = `${frames} fps · физика ${ms.toFixed(1)} мс ×${SUB} · порвано нитей ${broken} · стрелок ${runs}`;
    frames = 0; acc = 0; last = now;
  }
  requestAnimationFrame(loop);
}

applyLook();
newTights();
// дать колготкам «сесть» на ноги
for (let i = 0; i < 30; i++) step();
requestAnimationFrame(loop);
window.__sim = { tights, legs, step, camera, settings, get tightsNow() { return tights; } };
