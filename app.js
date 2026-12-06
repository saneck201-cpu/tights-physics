// Tights Physics v2
// Модель: MakeHuman base mesh (CC0) + морфы «взрослая женщина», запечено в assets/model.bin.
// Колготки: XPBD на CPU, нелинейно-эластичный нейлон, предрастяжение, трение о кожу,
// разрывы, стрелки с «перемычками» нитей, мягкая кожа под давлением ткани.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RGBELoader } from 'three/addons/loaders/RGBELoader.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

const isMobile = matchMedia('(pointer: coarse)').matches || innerWidth < 700;

// ============================================================================
// Параметры физики
// ============================================================================
const DT = 1 / 60;
let SUB = isMobile ? 6 : 10;
// масса частицы в солвере условная (=1), реальная ~4 мг → гравитация почти не влияет на натянутый нейлон
const GRAVITY = -0.03;
const MARGIN = 0.0016;          // толщина нейлона над кожей
const FRICTION = 0.35;          // трение нейлон/кожа за сабстеп
const DAMP = 0.997;

// Типы связей
const COURSE = 0, WALE = 1, SHEAR = 2, BEND = 3, RUNG = 4;
// XPBD compliance при ε=0 и нелинейное «запирание» α = α0/(1+K·ε²):
// нейлон с эластаном тянется очень легко, а к ~100–150% резко твердеет.
const A0 = [2.0e-5, 1.0e-5, 6.0e-5, 6.0e-4, 2.0e-4];
const KNL = [60, 60, 20, 0, 0];
const ACOMP = [4.0e-4, 4.0e-4, 4.0e-4, 6.0e-4, 1];
const PRE_COURSE = 0.88, PRE_WALE = 0.99, PRE_BAND = 0.8;

// Кожа
const SKIN_K = 1100, SKIN_C = 14, SKIN_PRESS = 14;   // вмятина от резинки/ткани ≈ 1–2 мм

// ============================================================================
// Загрузка модели
// ============================================================================
async function loadModel(url) {
  const buf = await (await fetch(url)).arrayBuffer();
  const hl = new DataView(buf).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hl)));
  const base = 4 + hl;
  const get = (k) => {
    const e = head[k];
    const C = e.t === '<f4' ? Float32Array : Uint32Array;
    return new C(buf, base + e.off, e.n).slice();
  };
  const out = {};
  for (const k in head) out[k] = get(k);
  return out;
}

function buildAdjacency(n, tri) {
  const sets = Array.from({ length: n }, () => new Set());
  for (let i = 0; i < tri.length; i += 3) {
    const a = tri[i], b = tri[i + 1], c = tri[i + 2];
    sets[a].add(b); sets[a].add(c); sets[b].add(a); sets[b].add(c); sets[c].add(a); sets[c].add(b);
  }
  const start = new Uint32Array(n + 1);
  for (let i = 0; i < n; i++) start[i + 1] = start[i] + sets[i].size;
  const list = new Uint32Array(start[n]);
  for (let i = 0; i < n; i++) { let k = start[i]; for (const j of sets[i]) list[k++] = j; }
  return { start, list };
}

// ============================================================================
// Кожа: тело с мягкими «вмятинами» вдоль нормали
// ============================================================================
class Skin {
  constructor(P, I, material) {
    this.n = P.length / 3;
    this.rest = P.slice();
    this.pos = P;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(this.pos, 3));
    g.setIndex(new THREE.BufferAttribute(I, 1));
    g.computeVertexNormals();
    this.restN = g.attributes.normal.array.slice();
    this.geometry = g;
    this.adj = buildAdjacency(this.n, I);
    this.dent = new Float32Array(this.n);
    this.vel = new Float32Array(this.n);
    this.force = new Float32Array(this.n);
    this.fcount = new Float32Array(this.n);
    this.grab = new Float32Array(this.n);
    this.tmp = new Float32Array(this.n);
    // активная (мягкая) зона — ноги и бёдра
    const act = [];
    for (let i = 0; i < this.n; i++) if (P[i * 3 + 1] < 1.08) act.push(i);
    this.active = Uint32Array.from(act);
    this.addSkinColor();
    this.mesh = new THREE.Mesh(g, material);
    this.mesh.castShadow = true; this.mesh.receiveShadow = true;
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0.7, 0), 1.0);
  }

  // лёгкая неоднородность цвета: колени, щиколотки, ступни чуть розовее
  addSkinColor() {
    const c = new Float32Array(this.n * 3), P = this.rest, N = this.restN;
    const g = (y, m, s) => Math.exp(-(((y - m) / s) ** 2));
    for (let i = 0; i < this.n; i++) {
      const y = P[i * 3 + 1], front = Math.max(0, N[i * 3 + 2]);
      const red = 0.10 * g(y, 0.47, 0.035) * front + 0.07 * g(y, 0.07, 0.05) + 0.05 * g(y, 0.02, 0.03);
      const n = (Math.sin(P[i * 3] * 91.3 + P[i * 3 + 1] * 47.1) * Math.sin(P[i * 3 + 2] * 77.7 + P[i * 3 + 1] * 23.9)) * 0.015;
      c[i * 3] = 1 + n; c[i * 3 + 1] = 1 - red * 0.9 + n; c[i * 3 + 2] = 1 - red + n;
    }
    this.geometry.setAttribute('color', new THREE.BufferAttribute(c, 3));
  }

  press(center, depth, radius) {
    const P = this.rest, cx = center.x, cy = center.y, cz = center.z;
    for (const i of this.active) {
      const d2 = (P[i * 3] - cx) ** 2 + (P[i * 3 + 1] - cy) ** 2 + (P[i * 3 + 2] - cz) ** 2;
      if (d2 > radius * radius * 4) continue;
      const g = Math.exp(-d2 / (radius * radius));
      this.grab[i] += 4000 * (depth * g - this.dent[i]) * g;
    }
  }

  step(dt) {
    const d = this.dent, v = this.vel, f = this.force, fc = this.fcount, gb = this.grab, A = this.active;
    for (let k = 0; k < A.length; k++) {
      const i = A[k];
      const F = (fc[i] > 0 ? f[i] / fc[i] : 0) + gb[i];
      v[i] += (F - SKIN_K * d[i] - SKIN_C * v[i]) * dt;
      d[i] += v[i] * dt;
      if (d[i] > 0.03) { d[i] = 0.03; v[i] = 0; } else if (d[i] < -0.008) { d[i] = -0.008; v[i] = 0; }
    }
    // мягкие ткани тянут соседей (Лаплас)
    const { start, list } = this.adj, t = this.tmp;
    for (let k = 0; k < A.length; k++) {
      const i = A[k]; let s = 0; const a = start[i], b = start[i + 1];
      for (let j = a; j < b; j++) s += d[list[j]];
      t[i] = d[i] + 0.35 * (s / (b - a) - d[i]);
    }
    for (let k = 0; k < A.length; k++) d[A[k]] = t[A[k]];
    f.fill(0); fc.fill(0); gb.fill(0);
    const P = this.pos, R = this.rest, N = this.restN;
    for (let k = 0; k < A.length; k++) {
      const i = A[k], i3 = i * 3;
      P[i3] = R[i3] - N[i3] * d[i]; P[i3 + 1] = R[i3 + 1] - N[i3 + 1] * d[i]; P[i3 + 2] = R[i3 + 2] - N[i3 + 2] * d[i];
    }
    this.geometry.attributes.position.needsUpdate = true;
    this.geometry.computeVertexNormals();
  }
}

// ============================================================================
// Колготки
// ============================================================================
class Tights {
  constructor(M, skin, material) {
    this.skin = skin;
    const R = M.tightsP, Q = M.tightsQ;
    const n = R.length / 3, nq = Q.length / 4;
    this.n = n; this.nq = nq; this.Q = Q;
    this.rest = R.slice();
    this.pos = R.slice(); this.prev = R.slice(); this.vel = new Float32Array(n * 3);
    this.skinIdx = M.tightsSkin.slice();
    this.invMass = new Float32Array(n).fill(1);
    this.grabbed = new Uint8Array(n);
    this.contact = new Uint8Array(n);
    this.stretch = new Float32Array(n); this.damage = new Float32Array(n); this.cstrain = new Float32Array(n);
    this.grabTarget = new Float32Array(n * 3); this.grabPrev = new Float32Array(n * 3);
    this.tearMul = 1;
    let topY = -1; for (let i = 0; i < n; i++) topY = Math.max(topY, R[i * 3 + 1]);
    this.topY = topY;

    // --- рёбра квадов
    const key = (a, b) => (a < b ? a * n + b : b * n + a);
    const emap = new Map();
    const ea = [], eb = [], eq0 = [], eq1 = [];
    const qe = new Int32Array(nq * 4);
    for (let q = 0; q < nq; q++) for (let s = 0; s < 4; s++) {
      const a = Q[q * 4 + s], b = Q[q * 4 + (s + 1) % 4], k = key(a, b);
      let e = emap.get(k);
      if (e === undefined) { e = ea.length; emap.set(k, e); ea.push(a); eb.push(b); eq0.push(q); eq1.push(-1); }
      else eq1[e] = q;
      qe[q * 4 + s] = e;
    }
    const nStruct = ea.length;
    this.qe = qe; this.eq0 = Int32Array.from(eq0); this.eq1 = Int32Array.from(eq1);
    // граница = резинка сверху → закреплена
    for (let e = 0; e < nStruct; e++) if (eq1[e] < 0) { this.invMass[ea[e]] = 0; this.invMass[eb[e]] = 0; }
    // стопы зафиксированы на ноге (обувь/пол не симулируем)
    for (let i = 0; i < n; i++) if (R[i * 3 + 1] < 0.12) this.invMass[i] = 0;

    // диагонали
    const qd = new Int32Array(nq * 2);
    for (let q = 0; q < nq; q++) {
      qd[q * 2] = ea.length; ea.push(Q[q * 4]); eb.push(Q[q * 4 + 2]);
      qd[q * 2 + 1] = ea.length; ea.push(Q[q * 4 + 1]); eb.push(Q[q * 4 + 3]);
    }
    this.qd = qd;
    // изгиб: через каждое внутреннее ребро соединяем «дальние» вершины соседних квадов
    const other = (q, a, b) => { for (let s = 0; s < 4; s++) { const v = Q[q * 4 + s]; if (v === a) { const p = Q[q * 4 + (s + 3) % 4], nx = Q[q * 4 + (s + 1) % 4]; return p === b ? nx : p; } } return -1; };
    const bendSeen = new Set(), qb = Array.from({ length: nq }, () => []);
    for (let e = 0; e < nStruct; e++) {
      const q0 = eq0[e], q1 = eq1[e]; if (q1 < 0) continue;
      for (const [a, b] of [[ea[e], eb[e]], [eb[e], ea[e]]]) {
        const d0 = other(q0, a, b), d1 = other(q1, a, b);
        if (d0 < 0 || d1 < 0 || d0 === d1) continue;
        const k = key(d0, d1); if (bendSeen.has(k)) continue; bendSeen.add(k);
        const id = ea.length; ea.push(d0); eb.push(d1); qb[q0].push(id); qb[q1].push(id);
      }
    }
    this.qb = qb;
    const E = ea.length; this.E = E; this.nStruct = nStruct;
    this.ea = Int32Array.from(ea); this.eb = Int32Array.from(eb);
    this.type = new Uint8Array(E); this.rest = new Float32Array(E); this.thr = new Float32Array(E);
    this.a0 = new Float32Array(E); this.knl = new Float32Array(E); this.ac = new Float32Array(E);
    this.alive = new Uint8Array(E).fill(1);
    this.band = new Uint8Array(E);
    const P = this.pos;
    for (let e = 0; e < E; e++) {
      const a = this.ea[e] * 3, b = this.eb[e] * 3;
      const dx = P[a] - P[b], dy = P[a + 1] - P[b + 1], dz = P[a + 2] - P[b + 2];
      const len = Math.sqrt(dx * dx + dy * dy + dz * dz);
      const ymax = Math.max(P[a + 1], P[b + 1]);
      const band = ymax > topY - 0.035;
      const toe = Math.min(P[a + 1], P[b + 1]) < 0.21;   // стопа и щиколотка: усиленная зона
      let t, fit;
      if (e < nStruct) {
        t = Math.abs(dy) / len > 0.55 ? WALE : COURSE;
        fit = t === COURSE ? (band ? PRE_BAND : toe ? 0.97 : PRE_COURSE) : (toe ? 1.0 : PRE_WALE);
      } else if (e < nStruct + nq * 2) { t = SHEAR; fit = 0.92; }
      else { t = BEND; fit = 0.93; }
      this.type[e] = t; this.rest[e] = len * fit;
      this.a0[e] = A0[t]; this.knl[e] = KNL[t]; this.ac[e] = ACOMP[t];
      const r = Math.random();
      this.thr[e] = t === COURSE ? 1.0 + 0.6 * r : t === WALE ? 1.3 + 0.7 * r : Infinity;
      if (band) this.thr[e] *= 3;
      if (toe) this.thr[e] = Infinity;
      this.band[e] = band || toe ? 1 : 0;
    }
    // ребра, инцидентные вершине (для деформации/повреждений)
    const cnt = new Uint32Array(n + 1);
    for (let e = 0; e < nStruct; e++) { cnt[this.ea[e] + 1]++; cnt[this.eb[e] + 1]++; }
    for (let i = 0; i < n; i++) cnt[i + 1] += cnt[i];
    const fill = cnt.slice(0, n), vlist = new Uint32Array(cnt[n]);
    for (let e = 0; e < nStruct; e++) { vlist[fill[this.ea[e]]++] = e; vlist[fill[this.eb[e]]++] = e; }
    this.vStart = cnt; this.vEdges = vlist;

    this.torn = new Uint8Array(nq);
    this.fronts = [];
    this.broken = 0;
    this.material = material;
    this.R = R.slice();
    // середины рёбер в «надетом» (rest) пространстве — для дыр-масок
    this.mid = new Float32Array(nStruct * 3);
    for (let e = 0; e < nStruct; e++) for (let c = 0; c < 3; c++) this.mid[e * 3 + c] = (R[this.ea[e] * 3 + c] + R[this.eb[e] * 3 + c]) / 2;
    this.holes = []; this.runList = []; this.uniformsDirty = true;
    this.comp = new Float32Array(n * 2);
    this.baseC = null; this.baseW = new Float32Array(n); this.swCur = new Float32Array(n);
    this.dead = new Float32Array(n);

    // --- геометрия
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(this.pos, 3));
    g.setAttribute('aStretch', new THREE.BufferAttribute(this.stretch, 1));
    g.setAttribute('aDamage', new THREE.BufferAttribute(this.damage, 1));
    g.setAttribute('aRest', new THREE.BufferAttribute(R.slice(), 3));
    g.setAttribute('aCyl', new THREE.BufferAttribute(Tights.cylCoords(R), 4));
    g.setAttribute('aComp', new THREE.BufferAttribute(this.comp, 2));
    g.setAttribute('aDead', new THREE.BufferAttribute(this.dead, 1));
    g.setIndex(new THREE.BufferAttribute(new Uint32Array(nq * 6), 1));
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0.6, 0), 1.2);
    this.geometry = g;
    this.dirty = true; this.rebuildIndex();
    this.mesh = new THREE.Mesh(g, material);
    this.mesh.renderOrder = 2;
    this.mesh.userData.tights = this;

    this.updateStretch();
  }

  rebuildIndex() {
    const ix = this.geometry.index.array, Q = this.Q; let c = 0;
    for (let q = 0; q < this.nq; q++) {
      const a = Q[q * 4], b = Q[q * 4 + 1], cc = Q[q * 4 + 2], d = Q[q * 4 + 3];
      ix[c++] = a; ix[c++] = b; ix[c++] = cc; ix[c++] = a; ix[c++] = cc; ix[c++] = d;
    }
    this.geometry.setDrawRange(0, c);
    this.geometry.index.needsUpdate = true;
    this.dirty = false;
  }
  // цилиндрические координаты по каждой ноге: u — дуга вокруг (м), v — высота, угол, радиус
  static cylCoords(R) {
    const n = R.length / 3, NB = 120, BS = 0.01;
    // центр и радиус ноги по высоте: среднее по слоям, затем сглаживание и линейная интерполяция
    const cx = [new Float64Array(NB), new Float64Array(NB)], cz = [new Float64Array(NB), new Float64Array(NB)];
    const cr = [new Float64Array(NB), new Float64Array(NB)], cn = [new Float64Array(NB), new Float64Array(NB)];
    const bin = (y) => Math.max(0, Math.min(NB - 1, Math.floor(y / BS)));
    for (let i = 0; i < n; i++) { const s = R[i * 3] > 0 ? 1 : 0, b = bin(R[i * 3 + 1]); cx[s][b] += R[i * 3]; cz[s][b] += R[i * 3 + 2]; cn[s][b]++; }
    const fillSmooth = (arr, cnt, s) => {
      for (let b = 0; b < NB; b++) arr[b] = cnt[b] ? arr[b] / cnt[b] : NaN;
      let last = NaN; for (let b = 0; b < NB; b++) { if (!isNaN(arr[b])) last = arr[b]; else arr[b] = last; }
      last = NaN; for (let b = NB - 1; b >= 0; b--) { if (!isNaN(arr[b])) last = arr[b]; else arr[b] = last; }
      for (let it = 0; it < 4; it++) { const t = arr.slice(); for (let b = 1; b < NB - 1; b++) arr[b] = (t[b - 1] + 2 * t[b] + t[b + 1]) / 4; }
    };
    for (const s of [0, 1]) { fillSmooth(cx[s], cn[s]); fillSmooth(cz[s], cn[s]); }
    const at = (arr, y) => { const f = Math.max(0, Math.min(NB - 1.001, y / BS - 0.5)), b = f | 0, t = f - b; return arr[b] * (1 - t) + arr[b + 1] * t; };
    for (let i = 0; i < n; i++) { const s = R[i * 3] > 0 ? 1 : 0, y = R[i * 3 + 1], b = bin(y); cr[s][b] += Math.hypot(R[i * 3] - at(cx[s], y), R[i * 3 + 2] - at(cz[s], y)); }
    for (const s of [0, 1]) fillSmooth(cr[s], cn[s]);
    const out = new Float32Array(n * 4);
    for (let i = 0; i < n; i++) {
      const s = R[i * 3] > 0 ? 1 : 0, y = R[i * 3 + 1];
      const r = at(cr[s], y), ang = Math.atan2(R[i * 3] - at(cx[s], y), R[i * 3 + 2] - at(cz[s], y));
      out[i * 4] = ang * r + s * 0.5; out[i * 4 + 1] = y; out[i * 4 + 2] = ang; out[i * 4 + 3] = r;
    }
    return out;
  }

  // дыра-маска: растёт, чтобы накрыть все разрывы рядом; ткань внутри физически распускается
  addHole(e) {
    const mx = this.mid[e * 3], my = this.mid[e * 3 + 1], mz = this.mid[e * 3 + 2];
    let best = null, bd = Infinity;
    for (const h of this.holes) {
      const d = Math.hypot(mx - h.x, (my - h.y) * 0.72, mz - h.z);
      if (d - h.r < bd) { bd = d - h.r; best = h; best.d = d; }
    }
    let h;
    if (best && (bd < 0.012 || this.holes.length >= 48)) { h = best; h.r = Math.min(0.05, Math.max(h.r, best.d * 1.05 + 0.002)); }
    else { h = { x: mx, y: my, z: mz, r: 0.0035 }; this.holes.push(h); }
    const r2 = (h.r * 0.85) ** 2, M = this.mid;
    for (let k = 0; k < this.nStruct; k++) {
      if (!this.alive[k]) continue;
      const dx = M[k * 3] - h.x, dy = (M[k * 3 + 1] - h.y) * 0.72, dz = M[k * 3 + 2] - h.z;
      if (dx * dx + dy * dy + dz * dz < r2) { this.alive[k] = 0; this.tearQuad(this.eq0[k]); this.tearQuad(this.eq1[k]); }
    }
    this.uniformsDirty = true;
    return h;
  }

  captureBase() { this.baseC = this.cstrain.slice(); this.baseW.set(this.swCur); }

  writeUniforms() {
    const u = this.material.userData.uniforms;
    const H = this.holes, Rn = this.runList;
    u.uHoleCount.value = Math.min(48, H.length);
    for (let i = 0; i < u.uHoleCount.value; i++) u.uHoles.value[i].set(H[i].x, H[i].y, H[i].z, H[i].r);
    u.uRunCount.value = Math.min(24, Rn.length);
    for (let i = 0; i < u.uRunCount.value; i++) { const r = Rn[i]; u.uRuns.value[i].set(r.x, r.z, r.y0, r.y1); u.uRunW.value[i] = r.w; }
    this.uniformsDirty = false;
  }

  tearQuad(q) {
    if (q < 0 || this.torn[q]) return;
    this.torn[q] = 1;
    this.alive[this.qd[q * 2]] = 0; this.alive[this.qd[q * 2 + 1]] = 0;
    for (const b of this.qb[q]) this.alive[b] = 0;
  }

  // разрыв ребра. spawn — вероятность пустить стрелку
  breakEdge(e, spawn = 0.1) {
    if (!this.alive[e] || e >= this.nStruct) return;
    const t = this.type[e];
    if (t === RUNG) { this.alive[e] = 0; return; }
    this.alive[e] = 0; this.broken++;
    this.tearQuad(this.eq0[e]); this.tearQuad(this.eq1[e]);
    const h = this.addHole(e);
    if (t === COURSE && !this.band[e] && this.fronts.length < 10 && this.runList.length < 24) {
      const L = Math.hypot(this.R[this.ea[e] * 3] - this.R[this.eb[e] * 3], this.R[this.ea[e] * 3 + 2] - this.R[this.eb[e] * 3 + 2]);
      for (const q of [this.eq0[e], this.eq1[e]]) {
        if (Math.random() >= spawn || this.runList.length >= 24) continue;
        const run = { x: h.x, z: h.z, y0: h.y, y1: h.y, w: Math.max(0.0012, L * 0.5) };
        this.runList.push(run);
        this.fronts.push({ e, q, len: 0, max: 5 + (Math.random() * 22) | 0, idle: 0, run });
      }
      this.uniformsDirty = true;
    }
  }

  // петли столбика распускаются: ребро становится «перемычкой» — тонкой нитью
  toRung(e) {
    this.type[e] = RUNG;
    this.rest[e] *= 1.7;            // нить с провисом
    this.a0[e] = A0[RUNG]; this.knl[e] = 0; this.ac[e] = ACOMP[RUNG];
    this.thr[e] = 1.2 + Math.random() * 1.5;
    this.tearQuad(this.eq0[e]); this.tearQuad(this.eq1[e]);
    this.broken++;
  }

  strain(e) {
    const P = this.pos, a = this.ea[e] * 3, b = this.eb[e] * 3;
    const dx = P[a] - P[b], dy = P[a + 1] - P[b + 1], dz = P[a + 2] - P[b + 2];
    return Math.sqrt(dx * dx + dy * dy + dz * dz) / this.rest[e] - 1;
  }

  runs() {
    const out = [];
    for (const f of this.fronts) {
      if (f.q < 0 || f.len > f.max) continue;
      const Qe = this.qe, q = f.q;
      let s = 0; while (s < 4 && Qe[q * 4 + s] !== f.e) s++;
      if (s === 4) continue;
      const e2 = Qe[q * 4 + (s + 2) % 4];
      if (this.band[e2] || (this.type[e2] !== COURSE && this.type[e2] !== RUNG)) continue;
      const nextQ = this.eq0[e2] === q ? this.eq1[e2] : this.eq0[e2];
      if (this.type[e2] === RUNG || !this.alive[e2]) { f.e = e2; f.q = nextQ; out.push(f); continue; }
      const st = this.strain(e2);
      if (st > 0.04) {
        if (Math.random() < Math.min(0.45, 0.12 * (st / 0.1) ** 2)) {
          this.toRung(e2); f.e = e2; f.q = nextQ; f.len++; f.idle = 0;
          const y = this.mid[e2 * 3 + 1];
          f.run.y0 = Math.min(f.run.y0, y); f.run.y1 = Math.max(f.run.y1, y); this.uniformsDirty = true;
        }
        out.push(f);
      } else if (++f.idle < 1200) out.push(f);
    }
    this.fronts = out;
  }

  predict(h, alpha) {
    const P = this.pos, Q = this.prev, V = this.vel, G = this.grabTarget, GP = this.grabPrev, W = this.invMass, gr = this.grabbed;
    for (let k = 0; k < this.n; k++) {
      const k3 = k * 3;
      Q[k3] = P[k3]; Q[k3 + 1] = P[k3 + 1]; Q[k3 + 2] = P[k3 + 2];
      if (gr[k]) {
        P[k3] = GP[k3] + (G[k3] - GP[k3]) * alpha;
        P[k3 + 1] = GP[k3 + 1] + (G[k3 + 1] - GP[k3 + 1]) * alpha;
        P[k3 + 2] = GP[k3 + 2] + (G[k3 + 2] - GP[k3 + 2]) * alpha;
        continue;
      }
      if (W[k] === 0) continue;
      V[k3 + 1] += GRAVITY * h;
      P[k3] += V[k3] * h; P[k3 + 1] += V[k3 + 1] * h; P[k3 + 2] += V[k3 + 2] * h;
    }
  }

  solve(h) {
    const P = this.pos, W = this.invMass, G = this.grabbed, h2 = h * h, tm = this.tearMul;
    const ea = this.ea, eb = this.eb, rest = this.rest, alive = this.alive, thr = this.thr;
    const a0 = this.a0, knl = this.knl, ac = this.ac, type = this.type, E = this.E;
    for (let e = 0; e < E; e++) {
      if (!alive[e]) continue;
      const A = ea[e], B = eb[e];
      const wa = G[A] ? 0 : W[A], wb = G[B] ? 0 : W[B], w = wa + wb;
      const a = A * 3, b = B * 3;
      const dx = P[a] - P[b], dy = P[a + 1] - P[b + 1], dz = P[a + 2] - P[b + 2];
      const len = Math.sqrt(dx * dx + dy * dy + dz * dz);
      if (len < 1e-9) continue;
      const C = len - rest[e], s = C / rest[e];
      if (s > thr[e] * tm) { this.breakEdge(e, 0.12); continue; }
      if (w === 0) continue;
      let alpha;
      if (C < 0) { if (type[e] === RUNG) continue; alpha = ac[e]; }
      else alpha = a0[e] / (1 + knl[e] * s * s);
      const dl = -C / (w + alpha / h2) / len;
      P[a] += wa * dl * dx; P[a + 1] += wa * dl * dy; P[a + 2] += wa * dl * dz;
      P[b] -= wb * dl * dx; P[b + 1] -= wb * dl * dy; P[b + 2] -= wb * dl * dz;
    }
  }

  collide() {
    const P = this.pos, Q = this.prev, S = this.skin.pos, N = this.skin.restN, si = this.skinIdx;
    for (let k = 0; k < this.n; k++) {
      this.contact[k] = 0;
      if (this.invMass[k] === 0 || this.grabbed[k]) continue;
      const k3 = k * 3, s3 = si[k] * 3;
      const nx = N[s3], ny = N[s3 + 1], nz = N[s3 + 2];
      const d = (P[k3] - S[s3]) * nx + (P[k3 + 1] - S[s3 + 1]) * ny + (P[k3 + 2] - S[s3 + 2]) * nz;
      // d сильно < 0 → частица «с другой стороны» (пах, между пальцами) — эта плоскость не её
      if (d < MARGIN && d > -0.006) {
        const push = Math.min(MARGIN - d, 0.0015);
        P[k3] += nx * push; P[k3 + 1] += ny * push; P[k3 + 2] += nz * push;
        const dpx = P[k3] - Q[k3], dpy = P[k3 + 1] - Q[k3 + 1], dpz = P[k3 + 2] - Q[k3 + 2];
        const dn = dpx * nx + dpy * ny + dpz * nz;
        P[k3] -= FRICTION * (dpx - dn * nx); P[k3 + 1] -= FRICTION * (dpy - dn * ny); P[k3 + 2] -= FRICTION * (dpz - dn * nz);
        this.contact[k] = 1;
      } else if (d < MARGIN + 0.002) this.contact[k] = 1;
    }
  }

  updateVel(h) {
    const P = this.pos, Q = this.prev, V = this.vel, inv = DAMP / h;
    for (let i = 0; i < this.n * 3; i++) V[i] = (P[i] - Q[i]) * inv;
  }

  // нитки соскальзывают — обновляем ближайшую вершину кожи прогулкой по графу
  retarget() {
    const P = this.pos, S = this.skin.pos, { start, list } = this.skin.adj, si = this.skinIdx;
    for (let k = 0; k < this.n; k++) {
      const k3 = k * 3; let s = si[k];
      for (let it = 0; it < 3; it++) {
        let best = s, bd = (P[k3] - S[s * 3]) ** 2 + (P[k3 + 1] - S[s * 3 + 1]) ** 2 + (P[k3 + 2] - S[s * 3 + 2]) ** 2;
        for (let j = start[s]; j < start[s + 1]; j++) {
          const t = list[j], d = (P[k3] - S[t * 3]) ** 2 + (P[k3 + 1] - S[t * 3 + 1]) ** 2 + (P[k3 + 2] - S[t * 3 + 2]) ** 2;
          if (d < bd) { bd = d; best = t; }
        }
        if (best === s) break; s = best;
      }
      si[k] = s;
    }
  }

  updateStretch() {
    const st = this.stretch, dm = this.damage, cs = this.cstrain, vs = this.vStart, ve = this.vEdges;
    for (let k = 0; k < this.n; k++) {
      let sc = 0, nc = 0, sw = 0, nw = 0, bad = 0, tot = 0;
      for (let j = vs[k]; j < vs[k + 1]; j++) {
        const e = ve[j]; tot++;
        if (!this.alive[e] || this.type[e] === RUNG) { bad++; continue; }
        const s = this.strain(e);
        if (this.type[e] === COURSE) { sc += s; nc++; } else { sw += s; nw++; }
      }
      sc = nc ? sc / nc : 0; sw = nw ? sw / nw : 0;
      cs[k] = sc; this.swCur[k] = sw;
      if (this.baseC) {
        this.comp[k * 2] = Math.min(1, Math.max(0, (this.baseC[k] - sc - 0.03) / 0.1));
        this.comp[k * 2 + 1] = Math.min(1, Math.max(0, (this.baseW[k] - sw - 0.03) / 0.08));
      }
      // частица без единой целой связи — обрывок: прячем и замораживаем
      if (nc + nw === 0 && this.invMass[k] !== 0 && !this.grabbed[k]) { this.dead[k] = 1; this.invMass[k] = 0; }
      // относительно растяжения «надетых» колготок (они уже растянуты на ~14%)
      st[k] = Math.max(0, (1 + Math.max(sc, 0)) * (1 + Math.max(sw, 0)) / (1.16 * 1.05) - 1);
      dm[k] = tot ? bad / tot : 0;
    }
  }

  postStep(frame) {
    if (frame % 3 === 0) this.retarget();
    this.updateStretch();
    // давление натянутой ткани на кожу
    const F = this.skin.force, FC = this.skin.fcount, cs = this.cstrain, si = this.skinIdx;
    for (let k = 0; k < this.n; k++) if (this.contact[k] && cs[k] > 0) { F[si[k]] += SKIN_PRESS * Math.min(cs[k], 0.6); FC[si[k]]++; }
    const g = this.geometry;
    g.attributes.position.needsUpdate = true;
    g.attributes.aStretch.needsUpdate = true;
    g.attributes.aDamage.needsUpdate = true;
    g.attributes.aComp.needsUpdate = true;
    g.attributes.aDead.needsUpdate = true;
    if (this.uniformsDirty) this.writeUniforms();
    g.computeVertexNormals();
  }

  // --- взаимодействие
  pinch(point, radius) {
    const P = this.pos, list = [];
    let best = -1, bd = Infinity;
    for (let k = 0; k < this.n; k++) {
      if (this.invMass[k] === 0) continue;
      const d = Math.hypot(P[k * 3] - point.x, P[k * 3 + 1] - point.y, P[k * 3 + 2] - point.z);
      if (d < bd) { bd = d; best = k; }
      if (d < radius) list.push(k);
    }
    if (!list.length && best >= 0) list.push(best);
    this.grabList = list;
    this.grabOffsets = list.map(k => [P[k * 3] - point.x, P[k * 3 + 1] - point.y, P[k * 3 + 2] - point.z]);
    for (const k of list) this.grabbed[k] = 1;
    this.setGrabTarget(point, true);
  }
  setGrabTarget(p, snap = false) {
    if (!this.grabList) return;
    this.grabPrev.set(this.grabTarget);
    this.grabList.forEach((k, m) => {
      const o = this.grabOffsets[m], k3 = k * 3;
      this.grabTarget[k3] = p.x + o[0]; this.grabTarget[k3 + 1] = p.y + o[1]; this.grabTarget[k3 + 2] = p.z + o[2];
      if (snap) { this.grabPrev[k3] = this.grabTarget[k3]; this.grabPrev[k3 + 1] = this.grabTarget[k3 + 1]; this.grabPrev[k3 + 2] = this.grabTarget[k3 + 2]; }
    });
  }
  settleGrab() { this.grabPrev.set(this.grabTarget); }
  release() { if (!this.grabList) return; for (const k of this.grabList) this.grabbed[k] = 0; this.grabList = null; }

  scratch(point, radius) {
    const P = this.pos, r2 = radius * radius;
    for (let e = 0; e < this.nStruct; e++) {
      if (!this.alive[e] || this.band[e] || this.type[e] === RUNG) continue;
      const a = this.ea[e] * 3, b = this.eb[e] * 3;
      const mx = (P[a] + P[b]) / 2 - point.x, my = (P[a + 1] + P[b + 1]) / 2 - point.y, mz = (P[a + 2] + P[b + 2]) / 2 - point.z;
      if (mx * mx + my * my + mz * mz > r2) continue;
      if (this.type[e] === COURSE) this.breakEdge(e, 0.55);
      else if (Math.random() < 0.35) this.breakEdge(e, 0);
    }
  }
}

// ============================================================================
// Материалы
// ============================================================================
function makeNoiseTexture(size, fn) {
  const c = document.createElement('canvas'); c.width = c.height = size;
  const x = c.getContext('2d'), img = x.createImageData(size, size);
  for (let j = 0; j < size; j++) for (let i = 0; i < size; i++) {
    const [r, g, b] = fn(i, j); const o = (j * size + i) * 4;
    img.data[o] = r; img.data[o + 1] = g; img.data[o + 2] = b; img.data[o + 3] = 255;
  }
  x.putImageData(img, 0, 0);
  const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.colorSpace = THREE.NoColorSpace;
  return t;
}

// микрорельеф кожи (поры) — карта высот → нормали, трипланарно в шейдере
function skinMaterial() {
  const N = 256, h = new Float32Array(N * N);
  for (let k = 0; k < 900; k++) { const x = Math.random() * N | 0, y = Math.random() * N | 0; h[y * N + x] -= 1; }
  for (let i = 0; i < N * N; i++) h[i] += (Math.random() - 0.5) * 0.25;
  const blur = (a) => { const o = new Float32Array(N * N); for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { let s = 0; for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) s += a[((y + dy + N) % N) * N + (x + dx + N) % N]; o[y * N + x] = s / 9; } return o; };
  const hb = blur(blur(h));
  const tex = makeNoiseTexture(N, (x, y) => {
    const dx = hb[y * N + (x + 1) % N] - hb[y * N + (x - 1 + N) % N], dy = hb[((y + 1) % N) * N + x] - hb[((y - 1 + N) % N) * N + x];
    const s = 2.2;
    return [128 + dx * s * 127 | 0, 128 + dy * s * 127 | 0, 255];
  });
  const m = new THREE.MeshPhysicalMaterial({
    color: 0xe7b9a0, roughness: 0.5, vertexColors: true,
    sheen: 0.35, sheenRoughness: 0.55, sheenColor: new THREE.Color(0xffd2c0),
    specularIntensity: 0.55,
  });
  m.userData.poreTex = tex;
  m.onBeforeCompile = (sh) => {
    sh.uniforms.uPores = { value: tex };
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vObjPos; varying vec3 vObjN;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvObjPos = position; vObjN = normal;');
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', '#include <common>\nuniform sampler2D uPores; varying vec3 vObjPos; varying vec3 vObjN;')
      .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
        {
          vec3 w = abs(normalize(vObjN)); w = pow(w, vec3(4.0)); w /= (w.x + w.y + w.z);
          vec3 p = vObjPos * 22.0;
          vec2 nx = texture2D(uPores, p.zy).xy * 2.0 - 1.0;
          vec2 ny = texture2D(uPores, p.xz).xy * 2.0 - 1.0;
          vec2 nz = texture2D(uPores, p.xy).xy * 2.0 - 1.0;
          vec3 bump = vec3(0.0, nx.y, nx.x) * w.x + vec3(ny.x, 0.0, ny.y) * w.y + vec3(nz.x, nz.y, 0.0) * w.z;
          normal = normalize(normal + (viewMatrix * vec4(bump * 0.35, 0.0)).xyz);
        }`)
      // мягкий «подповерхностный» перелив: тёплый wrap-свет в полутенях
      .replace('vec3 totalDiffuse = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse;',
        `vec3 totalDiffuse = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse;
         totalDiffuse += diffuseColor.rgb * vec3(0.55, 0.16, 0.08) * 0.22 * (1.0 - saturate(dot(normal, normalize(vViewPosition)))) * length(reflectedLight.indirectDiffuse + 0.1);`);
  };
  return m;
}

function tightsMaterial() {
  const m = new THREE.MeshPhysicalMaterial({
    color: 0x0c0c0f, roughness: 0.42, metalness: 0,
    sheen: 1.0, sheenRoughness: 0.32, sheenColor: new THREE.Color(0x9a9aa6),
    specularIntensity: 0.9, side: THREE.DoubleSide,
    transparent: true, depthWrite: false,
    blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
  });
  m.userData.uniforms = {
    uDensity: { value: 0.6 }, uSpecKeep: { value: 0.45 },
    uHoles: { value: Array.from({ length: 48 }, () => new THREE.Vector4()) }, uHoleCount: { value: 0 },
    uRuns: { value: Array.from({ length: 24 }, () => new THREE.Vector4()) }, uRunW: { value: new Array(24).fill(0) }, uRunCount: { value: 0 },
    uPattern: { value: 0 }, uGlint: { value: 0.2 }, uFrost: { value: 0.3 }, uWeave: { value: 1.0 },
    uKeyDir: { value: new THREE.Vector3(0, 1, 0) },
  };
  m.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, m.userData.uniforms);
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', `#include <common>
        attribute float aStretch; attribute float aDamage; attribute vec3 aRest; attribute vec4 aCyl; attribute vec2 aComp; attribute float aDead;
        varying float vStretch; varying vec3 vRest; varying vec4 vCyl; varying vec2 vComp; varying float vDead;`)
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvStretch = aStretch; vRest = aRest; vCyl = aCyl; vComp = aComp; vDead = aDead;');
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', `#include <common>
        uniform float uDensity; uniform float uSpecKeep;
        uniform vec4 uHoles[48]; uniform int uHoleCount;
        uniform vec4 uRuns[24]; uniform float uRunW[24]; uniform int uRunCount;
        uniform int uPattern; uniform float uGlint; uniform float uFrost; uniform float uWeave; uniform vec3 uKeyDir;
        varying float vStretch; varying vec3 vRest; varying vec4 vCyl; varying vec2 vComp; varying float vDead;
        float h21(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
        float h31(vec3 p) { return fract(sin(dot(p, vec3(127.1, 311.7, 74.7))) * 43758.5453); }
        float vn3(vec3 p) {
          vec3 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
          return mix(mix(mix(h31(i), h31(i + vec3(1,0,0)), f.x), mix(h31(i + vec3(0,1,0)), h31(i + vec3(1,1,0)), f.x), f.y),
                     mix(mix(h31(i + vec3(0,0,1)), h31(i + vec3(1,0,1)), f.x), mix(h31(i + vec3(0,1,1)), h31(i + vec3(1,1,1)), f.x), f.y), f.z);
        }`)
      .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
        float fray = 0.0, rungCov = 0.0, Ag = 1.0;
        if (vDead > 0.001 || vStretch > 2.6) discard;
        {
          // ---- дыры и стрелки (маска в «надетом» пространстве: края круглые, не зависят от сетки)
          float rough = vn3(vRest * 650.0) * 0.6 + vn3(vRest * 2100.0) * 0.4;
          for (int i = 0; i < 48; i++) {
            if (i >= uHoleCount) break;
            vec4 h = uHoles[i];
            vec3 d = (vRest - h.xyz) * vec3(1.0, 0.72, 1.0);
            float nd = length(d) / h.w + (rough - 0.5) * 0.5;
            if (nd < 1.0) discard;
            fray = max(fray, 1.0 - smoothstep(1.0, 1.5, nd));
          }
          for (int i = 0; i < 24; i++) {
            if (i >= uRunCount) break;
            vec4 r = uRuns[i];
            float yy = vRest.y, ext = 0.007;
            if (yy < r.z - ext || yy > r.w + ext) continue;
            float tip = clamp(min(yy - (r.z - ext), (r.w + ext) - yy) / ext, 0.0, 1.0);
            float we = uRunW[i] * mix(0.12, 1.0, tip);
            float nd = length(vRest.xz - r.xy) / we + (rough - 0.5) * 0.45;
            if (nd < 1.0) {
              // лесенка: поперечные нитки-перемычки
              float t = yy / 0.0012, lw = fwidth(t);
              float cov = lw > 0.4 ? 0.18 : 1.0 - smoothstep(0.09 - lw, 0.09 + lw, abs(fract(t) - 0.5) - 0.41);
              if (cov < 0.04) discard;
              rungCov = max(rungCov, cov);
            }
            fray = max(fray, 1.0 - smoothstep(1.0, 1.8, nd));
          }

          float ndv = clamp(abs(dot(normal, normalize(vViewPosition))), 0.04, 1.0);
          // растянутые нити расходятся → ткань тоньше
          float dens = uDensity / (1.0 + 2.0 * vStretch);
          vec2 uv = vCyl.xy;

          // ---- узоры
          if (uPattern == 1) {            // горошек
            vec2 g = uv / 0.009; g.x += 0.5 * mod(floor(g.y), 2.0);
            float d = length((fract(g) - 0.5) * 0.009), aa = fwidth(d) + 1e-6;
            float mk = 1.0 - smoothstep(0.0013 - aa, 0.0013 + aa, d);
            dens = mix(dens, min(0.97, dens * 1.6 + 0.3), mk);
          } else if (uPattern == 2) {     // сетка
            vec2 q = uv / 0.0075; vec2 rr = vec2(q.x + q.y, q.x - q.y);
            vec2 f = 0.5 - abs(fract(rr) - 0.5); float l = min(f.x, f.y), aa = fwidth(l) + 1e-6;
            float mk = aa > 0.25 ? 0.24 : 1.0 - smoothstep(0.06 - aa, 0.06 + aa, l);
            if (mk < 0.02) discard;
            dens = mk * 0.96;
          } else if (uPattern == 3) {     // шов сзади
            float dist = (PI - abs(vCyl.z)) * vCyl.w, aa = fwidth(dist) + 1e-6;
            float mk = (1.0 - smoothstep(0.0009 - aa, 0.0009 + aa, dist)) * step(0.13, vRest.y) * (1.0 - step(0.8, vRest.y));
            dens = mix(dens, 0.97, mk);
          }

          // ---- «иней»: матовый рассеивающий слой, при растяжении уходит
          float frost = uFrost * (1.0 - smoothstep(0.05, 0.5, vStretch));
          diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.62, 0.62, 0.66), frost * 0.22);
          dens += frost * 0.05 * (1.0 - dens);

          // ---- распущенная кайма у дыр: светлее и гуще
          dens = clamp(dens + fray * 0.4, 0.0, 0.995);
          diffuseColor.rgb = mix(diffuseColor.rgb, diffuseColor.rgb * 0.55 + vec3(0.32, 0.31, 0.30), fray * 0.6);
          if (rungCov > 0.0) { dens = 0.92 * rungCov; diffuseColor.rgb = diffuseColor.rgb * 0.7 + 0.12; }

          // закон Бера: под углом луч проходит больше нитей → по краям ноги темнее
          Ag = 1.0 - pow(1.0 - dens, 1.0 / ndv);
          diffuseColor.a = Ag;

          // ---- рельеф плетения и складки от сжатия (по цилиндрическим координатам)
          vec3 pos = -vViewPosition;
          vec3 dp1 = dFdx(pos), dp2 = dFdy(pos); vec2 du1 = dFdx(uv), du2 = dFdy(uv);
          if (length(du1) + length(du2) < 0.02) {
            vec3 p2 = cross(dp2, normal), p1 = cross(normal, dp1);
            vec3 T = p2 * du1.x + p1 * du2.x, B = p2 * du1.y + p1 * du2.y;
            float im = inversesqrt(max(max(dot(T, T), dot(B, B)), 1e-24)); T *= im; B *= im;
            float fu = 6.2832 / 0.0007, fv = 6.2832 / 0.0009;
            float fade = 1.0 - clamp(length(fwidth(uv)) * fu * 0.3, 0.0, 1.0);
            float A = 0.000045 * fade * uWeave;
            float sU = A * fu * cos(uv.x * fu) * sin(uv.y * fv + 1.3 * sin(uv.x * fu * 0.5));
            float sV = A * fv * sin(uv.x * fu) * cos(uv.y * fv + 1.3 * sin(uv.x * fu * 0.5));
            // складки: сжатие поперёк → вертикальные, вдоль → горизонтальные (как под коленом)
            float wc = 6.2832 / 0.0055, ww = 6.2832 / 0.0042;
            float nwob = vn3(vRest * 180.0);
            sU += vComp.x * 0.00035 * wc * cos(uv.x * wc + nwob * 5.0) * (0.6 + 0.8 * nwob);
            sV += vComp.y * 0.00035 * ww * cos(uv.y * ww + nwob * 5.0) * (0.6 + 0.8 * nwob);
            normal = normalize(normal - T * sU - B * sV);
          }
        }`)
      .replace('#include <opaque_fragment>', `
        #ifdef USE_SHEEN
          vec3 tDiff = totalDiffuse * sheenEnergyComp;
        #else
          vec3 tDiff = totalDiffuse;
        #endif
        vec3 tSpec = outgoingLight - tDiff;
        // ---- блёстки: редкие волокна ловят ключевой свет
        vec3 glint = vec3(0.0);
        {
          vec2 cell = floor(vCyl.xy / 0.0018);
          float px = length(fwidth(vCyl.xy)) / 0.0018;
          if (uGlint > 0.0 && px < 1.6 && h21(cell) > 1.0 - 0.14 * uGlint) {
            vec3 j = vec3(h21(cell + 1.7), h21(cell + 4.3), h21(cell + 9.1)) - 0.5;
            vec3 Ng = normalize(normal + j * 0.9);
            vec3 H = normalize(uKeyDir + normalize(vViewPosition));
            float spot = 1.0 - smoothstep(0.12, 0.32, length(fract(vCyl.xy / 0.0018) - 0.5));
            glint = vec3(1.0, 0.96, 0.9) * pow(max(dot(Ng, H), 0.0), 260.0) * 28.0 * spot * (1.0 - px / 1.6) * uGlint;
          }
        }
        float Acov = diffuseColor.a;
        gl_FragColor = vec4(tDiff * Acov + (tSpec + glint) * mix(Acov, 1.0, uSpecKeep), Acov);`);
  };
  return m;
}

function knitMaterial(color) {
  // рубчик вязки: вертикальные рёбра
  const N = 128;
  const tex = makeNoiseTexture(N, (x, y) => {
    const rib = Math.sin(x / N * Math.PI * 2 * 8);
    const loop = Math.sin(y / N * Math.PI * 2 * 16 + (Math.floor(x / (N / 16)) % 2) * Math.PI);
    const nx = Math.cos(x / N * Math.PI * 2 * 8) * 0.7, ny = Math.cos(y / N * Math.PI * 2 * 16) * 0.25 * (0.5 + 0.5 * rib);
    return [128 + nx * 120 | 0, 128 + ny * 120 + loop * 6 | 0, 255];
  });
  const m = new THREE.MeshPhysicalMaterial({ color, roughness: 0.92, sheen: 1, sheenRoughness: 0.7, sheenColor: new THREE.Color(0xffffff).multiplyScalar(0.5), side: THREE.DoubleSide });
  m.onBeforeCompile = (sh) => {
    sh.uniforms.uKnit = { value: tex };
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vObjPos; varying vec3 vObjN;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvObjPos = position; vObjN = normal;');
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', '#include <common>\nuniform sampler2D uKnit; varying vec3 vObjPos; varying vec3 vObjN;')
      .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
        {
          vec3 w = abs(normalize(vObjN)); w = pow(w, vec3(3.0)); w /= (w.x + w.y + w.z);
          vec3 p = vObjPos * vec3(55.0, 30.0, 55.0);
          vec2 a = texture2D(uKnit, p.zy).xy * 2.0 - 1.0, b = texture2D(uKnit, p.xz).xy * 2.0 - 1.0, c = texture2D(uKnit, p.xy).xy * 2.0 - 1.0;
          vec3 bump = vec3(0.0, a.y, a.x) * w.x + vec3(b.x, 0.0, b.y) * w.y + vec3(c.x, c.y, 0.0) * w.z;
          normal = normalize(normal + (viewMatrix * vec4(bump * 0.6, 0.0)).xyz);
        }`);
  };
  return m;
}

// ============================================================================
// Сцена
// ============================================================================
const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, isMobile ? 1.5 : 2));
renderer.setSize(innerWidth, innerHeight);
renderer.toneMapping = THREE.AgXToneMapping;
renderer.toneMappingExposure = 0.95;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
document.getElementById('stage').appendChild(renderer.domElement);

const BG = new THREE.Color(0x15130f);
const scene = new THREE.Scene();
scene.background = BG;
scene.fog = new THREE.Fog(BG, 2.6, 6);

const camera = new THREE.PerspectiveCamera(30, innerWidth / innerHeight, 0.03, 30);
camera.position.set(0.62, 0.52, 1.85);

// свет: тёплый ключевой прожектор (пятно на полу) + холодный контровой (блик по силуэту нейлона)
const key = new THREE.SpotLight(0xfff0e0, 22, 0, 0.45, 0.8, 1.5);
key.position.set(1.3, 3.0, 2.1);
key.target.position.set(0, 0.45, 0);
key.castShadow = true;
key.shadow.mapSize.set(2048, 2048);
key.shadow.bias = -0.0002; key.shadow.normalBias = 0.012; key.shadow.radius = 5;
key.shadow.camera.near = 1; key.shadow.camera.far = 7;
scene.add(key, key.target);
const rim = new THREE.DirectionalLight(0xbcd2ff, 1.9); rim.position.set(-1.8, 1.2, -2.2); scene.add(rim);
const rim2 = new THREE.DirectionalLight(0xffcfa8, 1.8); rim2.position.set(2.0, 0.7, -1.4); scene.add(rim2);
const fill = new THREE.DirectionalLight(0xfff2e6, 0.35); fill.position.set(-1.5, 0.8, 2.0); scene.add(fill);
scene.add(new THREE.HemisphereLight(0x8a8fa0, 0x1a1410, 0.12));

// пол, растворяющийся в фоне
const floorMat = new THREE.MeshLambertMaterial({ color: 0x2a2520 });
const floor = new THREE.Mesh(new THREE.CircleGeometry(8, 96), floorMat);
floor.rotation.x = -Math.PI / 2; floor.receiveShadow = true; scene.add(floor);

new RGBELoader().load('assets/venice_sunset_1k.hdr', (hdr) => {
  hdr.mapping = THREE.EquirectangularReflectionMapping;
  const pm = new THREE.PMREMGenerator(renderer);
  scene.environment = pm.fromEquirectangular(hdr).texture;
  scene.environmentIntensity = 0.3;
  scene.environmentRotation = new THREE.Euler(0, 2.2, 0);
  hdr.dispose(); pm.dispose();
});

// постобработка: MSAA + ambient occlusion
const rt = new THREE.WebGLRenderTarget(innerWidth, innerHeight, { type: THREE.HalfFloatType, samples: isMobile ? 2 : 4 });
const composer = new EffectComposer(renderer, rt);
composer.addPass(new RenderPass(scene, camera));
let gtao = null;
if (!isMobile) {
  gtao = new GTAOPass(scene, camera, innerWidth, innerHeight);
  gtao.output = GTAOPass.OUTPUT.Default;
  gtao.blendIntensity = 0.9;
  gtao.updateGtaoMaterial({ radius: 0.12, distanceExponent: 1.5, thickness: 1, scale: 1.2, samples: 16 });
  gtao.updatePdMaterial({ lumaPhi: 10, depthPhi: 2, normalPhi: 3, radius: 6, rings: 2, samples: 16 });
  composer.addPass(gtao);
}
composer.addPass(new OutputPass());

const controls = new OrbitControls(camera, renderer.domElement);

// ============================================================================
// Сборка персонажа
// ============================================================================
const COLORS = [
  { name: 'чёрные', c: 0x0b0b0e, sheen: 0x8f8f9c },
  { name: 'телесные', c: 0xb98a6e, sheen: 0xf0d2bf },
  { name: 'кофе', c: 0x3d2519, sheen: 0xb08a70 },
  { name: 'графит', c: 0x34353c, sheen: 0xb4b6c2 },
  { name: 'бордо', c: 0x3a0812, sheen: 0xc07080 },
  { name: 'белые', c: 0xeeebe6, sheen: 0xffffff },
];
const settings = { mode: 'pull', denier: 30, strength: 1, color: 0, skirt: true, pattern: 0, glint: 0.2, frost: 0.3 };

const skinMat = skinMaterial();
const tMat = tightsMaterial();
let skin, tights, skirt, sweater, M;

async function init() {
  M = await loadModel('assets/model.bin');
  skin = new Skin(M.bodyP.slice(), M.bodyI, skinMat);
  scene.add(skin.mesh);

  const mk = (P, I, mat) => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(P, 3)); g.setIndex(new THREE.BufferAttribute(I, 1));
    g.computeVertexNormals();
    const m = new THREE.Mesh(g, mat); m.castShadow = true; m.receiveShadow = true; return m;
  };
  skirt = mk(M.skirtP, M.skirtI, new THREE.MeshPhysicalMaterial({ color: 0x1b1d24, roughness: 0.78, sheen: 0.6, sheenRoughness: 0.5, sheenColor: new THREE.Color(0x50566a), side: THREE.DoubleSide }));
  sweater = mk(M.sweaterP, M.sweaterI, knitMaterial(0xa89a88));
  scene.add(skirt, sweater);

  newTights();
  applyLook();
  controls.target.set(0, 0.46, 0);
  controls.enableDamping = true; controls.dampingFactor = 0.08;
  controls.enablePan = false;
  controls.minDistance = 0.45; controls.maxDistance = 2.3;
  controls.minPolarAngle = 1.15; controls.maxPolarAngle = 1.78;
  controls.update();
  // дать колготкам «сесть» (без разрывов)
  tights.tearMul = 1e9;
  for (let i = 0; i < 60; i++) step();
  tights.tearMul = settings.strength; tights.captureBase(); settled = true;
  document.getElementById('loading').classList.add('hide');
  requestAnimationFrame(loop);
}

function newTights() {
  if (tights) { scene.remove(tights.mesh); tights.geometry.dispose(); }
  tights = new Tights(M, skin, tMat);
  tights.tearMul = settings.strength;
  scene.add(tights.mesh);
  skin.dent.fill(0); skin.vel.fill(0);
  if (settled) { tights.tearMul = 1e9; for (let i = 0; i < 40; i++) step(); tights.tearMul = settings.strength; tights.captureBase(); }
}
let settled = false;

function applyLook() {
  const dens = 1 - Math.exp(-settings.denier / 25);
  tMat.userData.uniforms.uDensity.value = dens;
  const c = COLORS[settings.color];
  tMat.color.setHex(c.c);
  tMat.sheenColor.setHex(c.sheen).multiplyScalar(0.35 + 0.5 * (1 - dens));
  if (skirt) skirt.visible = settings.skirt;
}

// ============================================================================
// UI
// ============================================================================
const $ = (s) => document.querySelector(s);
document.querySelectorAll('[data-mode]').forEach(b => b.addEventListener('click', () => {
  settings.mode = b.dataset.mode;
  document.querySelectorAll('[data-mode]').forEach(x => x.classList.toggle('on', x === b));
}));
$('#den').addEventListener('input', (e) => { settings.denier = +e.target.value; $('#denv').textContent = e.target.value; applyLook(); });
$('#str').addEventListener('input', (e) => { settings.strength = +e.target.value; $('#strv').textContent = (+e.target.value).toFixed(1); if (tights) tights.tearMul = settings.strength; });
$('#skirt').addEventListener('change', (e) => { settings.skirt = e.target.checked; applyLook(); });
$('#reset').addEventListener('click', () => newTights());
const U = () => tMat.userData.uniforms;
document.querySelectorAll('[data-pat]').forEach(b => b.addEventListener('click', () => {
  settings.pattern = +b.dataset.pat; U().uPattern.value = settings.pattern;
  document.querySelectorAll('[data-pat]').forEach(x => x.classList.toggle('on', x === b));
}));
$('#glint').addEventListener('input', (e) => { settings.glint = +e.target.value; U().uGlint.value = settings.glint; });
$('#frost').addEventListener('input', (e) => { settings.frost = +e.target.value; U().uFrost.value = settings.frost; });
$('#panelToggle').addEventListener('click', () => $('#panel').classList.toggle('open'));
if (!isMobile) $('#panel').classList.add('open');
COLORS.forEach((c, i) => {
  const s = document.createElement('button');
  s.className = 'sw' + (i === settings.color ? ' on' : ''); s.title = c.name;
  s.style.background = '#' + c.c.toString(16).padStart(6, '0');
  s.addEventListener('click', () => { settings.color = i; document.querySelectorAll('.sw').forEach(x => x.classList.toggle('on', x === s)); applyLook(); });
  $('#colors').appendChild(s);
});

// ============================================================================
// Ввод
// ============================================================================
const raycaster = new THREE.Raycaster();
const ndc = new THREE.Vector2();
const plane = new THREE.Plane();
const tmp = new THREE.Vector3();
let action = null;

function setRay(e) {
  const r = renderer.domElement.getBoundingClientRect();
  ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  raycaster.setFromCamera(ndc, camera);
}
function pick(e) {
  setRay(e);
  const objs = [tights.mesh, skin.mesh, sweater]; if (skirt.visible) objs.push(skirt);
  const h = raycaster.intersectObjects(objs, false)[0];
  return h && (h.object === tights.mesh || h.object === skin.mesh) ? h : null;
}
renderer.domElement.addEventListener('pointerdown', (e) => {
  if (e.button !== 0 || !tights) return;
  const hit = pick(e);
  if (!hit) return;
  controls.enabled = false;
  renderer.domElement.setPointerCapture(e.pointerId);
  $('#hint').classList.add('hide');
  const onTights = hit.object === tights.mesh;
  if (settings.mode === 'pull' && onTights) {
    tights.pinch(hit.point, 0.017);
    plane.setFromNormalAndCoplanarPoint(camera.getWorldDirection(tmp).clone(), hit.point);
    action = { kind: 'pull' };
  } else if (settings.mode === 'scratch') {
    if (onTights) tights.scratch(hit.point, 0.0045);
    action = { kind: 'scratch' };
  } else {
    action = { kind: 'press', point: hit.point.clone() };
  }
}, { capture: true });
renderer.domElement.addEventListener('pointermove', (e) => {
  if (!action) return;
  if (action.kind === 'pull') { setRay(e); if (raycaster.ray.intersectPlane(plane, tmp)) action.target = tmp.clone(); return; }
  const hit = pick(e); if (!hit) return;
  if (action.kind === 'scratch') { if (hit.object === tights.mesh) tights.scratch(hit.point, 0.0045); }
  else action.point = hit.point.clone();
});
const end = () => { if (action && action.kind === 'pull') tights.release(); action = null; controls.enabled = true; };
renderer.domElement.addEventListener('pointerup', end);
renderer.domElement.addEventListener('pointercancel', end);

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight); composer.setSize(innerWidth, innerHeight);
});

// ============================================================================
// Цикл
// ============================================================================
let frame = 0;
function step() {
  if (action && action.kind === 'pull') {
    if (action.target) { tights.setGrabTarget(action.target); action.target = null; } else tights.settleGrab();
  }
  if (action && action.kind === 'press') skin.press(action.point, 0.014, 0.018);
  const h = DT / SUB;
  for (let s = 0; s < SUB; s++) {
    tights.predict(h, (s + 1) / SUB); tights.solve(h); tights.collide(); tights.updateVel(h);
  }
  tights.runs();
  tights.postStep(frame++);
  skin.step(DT);
}

const keyDir = tMat.userData.uniforms.uKeyDir.value;
const stats = $('#stats');
let fc = 0, acc = 0, last = performance.now();
function loop(now) {
  const t0 = performance.now();
  step();
  const ms = performance.now() - t0;
  controls.update();
  keyDir.subVectors(key.position, key.target.position).normalize().transformDirection(camera.matrixWorldInverse);
  composer.render();
  fc++; acc += ms;
  if (now - last > 1000) {
    const avg = acc / fc;
    if (avg > 11 && SUB > 4) SUB--; else if (avg < 5 && SUB < 10) SUB++;
    stats.textContent = `${fc} fps · физика ${avg.toFixed(1)} мс ×${SUB} · порвано ${tights.broken} · стрелок ${tights.fronts.length}`;
    fc = 0; acc = 0; last = now;
  }
  requestAnimationFrame(loop);
}

init().catch((e) => { document.getElementById('loading').textContent = 'Ошибка загрузки: ' + e.message; console.error(e); });
window.__app = { get tights() { return tights; }, get skin() { return skin; }, camera, step, settings, controls };
