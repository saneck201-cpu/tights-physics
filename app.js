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
  constructor(M, skin, material, rungMaterial) {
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
    this.rungs = [];
    this.broken = 0;

    // --- геометрия
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(this.pos, 3));
    g.setAttribute('aStretch', new THREE.BufferAttribute(this.stretch, 1));
    g.setAttribute('aDamage', new THREE.BufferAttribute(this.damage, 1));
    g.setAttribute('aRest', new THREE.BufferAttribute(R.slice(), 3));
    g.setIndex(new THREE.BufferAttribute(new Uint32Array(nq * 6), 1));
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0.6, 0), 1.2);
    this.geometry = g;
    this.dirty = true; this.rebuildIndex();
    this.mesh = new THREE.Mesh(g, material);
    this.mesh.renderOrder = 2;
    this.mesh.userData.tights = this;

    const rg = new THREE.BufferGeometry();
    rg.setAttribute('position', g.attributes.position);
    rg.setIndex(new THREE.BufferAttribute(new Uint32Array(20000), 1));
    rg.setDrawRange(0, 0);
    rg.boundingSphere = g.boundingSphere;
    this.rungGeo = rg;
    this.rungMesh = new THREE.LineSegments(rg, rungMaterial);
    this.rungMesh.renderOrder = 3;
    this.rungsDirty = false;

    this.updateStretch();
  }

  rebuildIndex() {
    const ix = this.geometry.index.array, Q = this.Q; let c = 0;
    for (let q = 0; q < this.nq; q++) {
      if (this.torn[q]) continue;
      const a = Q[q * 4], b = Q[q * 4 + 1], cc = Q[q * 4 + 2], d = Q[q * 4 + 3];
      ix[c++] = a; ix[c++] = b; ix[c++] = cc; ix[c++] = a; ix[c++] = cc; ix[c++] = d;
    }
    this.geometry.setDrawRange(0, c);
    this.geometry.index.needsUpdate = true;
    this.dirty = false;
  }
  rebuildRungs() {
    const ix = this.rungGeo.index.array; let c = 0;
    for (const e of this.rungs) { if (!this.alive[e] || c > ix.length - 2) continue; ix[c++] = this.ea[e]; ix[c++] = this.eb[e]; }
    this.rungGeo.setDrawRange(0, c);
    this.rungGeo.index.needsUpdate = true;
    this.rungsDirty = false;
  }

  tearQuad(q) {
    if (q < 0 || this.torn[q]) return;
    this.torn[q] = 1;
    this.alive[this.qd[q * 2]] = 0; this.alive[this.qd[q * 2 + 1]] = 0;
    for (const b of this.qb[q]) this.alive[b] = 0;
    this.dirty = true;
  }

  // разрыв ребра. spawn — вероятность пустить стрелку
  breakEdge(e, spawn = 0.1) {
    if (!this.alive[e] || e >= this.nStruct) return;
    const t = this.type[e];
    if (t === RUNG) { this.alive[e] = 0; this.rungsDirty = true; return; }
    this.alive[e] = 0; this.broken++;
    this.tearQuad(this.eq0[e]); this.tearQuad(this.eq1[e]);
    if (t === COURSE && !this.band[e] && this.fronts.length < 10) {
      if (Math.random() < spawn) this.fronts.push({ e, q: this.eq0[e], len: 0, max: 10 + (Math.random() * 45) | 0, idle: 0 });
      if (Math.random() < spawn) this.fronts.push({ e, q: this.eq1[e], len: 0, max: 10 + (Math.random() * 45) | 0, idle: 0 });
    }
  }

  // петли столбика распускаются: ребро становится «перемычкой» — тонкой нитью
  toRung(e) {
    this.type[e] = RUNG;
    this.rest[e] *= 1.7;            // нить с провисом
    this.a0[e] = A0[RUNG]; this.knl[e] = 0; this.ac[e] = ACOMP[RUNG];
    this.thr[e] = 1.2 + Math.random() * 1.5;
    this.tearQuad(this.eq0[e]); this.tearQuad(this.eq1[e]);
    this.rungs.push(e); this.rungsDirty = true; this.broken++;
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
        if (Math.random() < Math.min(0.45, 0.12 * (st / 0.1) ** 2)) { this.toRung(e2); f.e = e2; f.q = nextQ; f.len++; f.idle = 0; }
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
      cs[k] = sc;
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
    if (this.dirty) this.rebuildIndex();
    if (this.rungsDirty) this.rebuildRungs();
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
  m.userData.uniforms = { uDensity: { value: 0.6 }, uSpecKeep: { value: 0.65 } };
  m.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, m.userData.uniforms);
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', '#include <common>\nattribute float aStretch; attribute float aDamage; attribute vec3 aRest;\nvarying float vStretch; varying float vDamage; varying vec3 vRest;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvStretch = aStretch; vDamage = aDamage; vRest = aRest;');
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', '#include <common>\nuniform float uDensity; uniform float uSpecKeep; varying float vStretch; varying float vDamage; varying vec3 vRest;')
      .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
        {
          float ndv = clamp(abs(dot(normal, normalize(vViewPosition))), 0.04, 1.0);
          // растянутые нити расходятся → ткань тоньше
          float dens = uDensity / (1.0 + 2.0 * vStretch);
          // вязка: мелкие петли, гаснут на расстоянии (без муара)
          vec3 gp = vRest * vec3(1500.0, 1100.0, 1500.0);
          float fw = clamp(length(fwidth(gp)) * 0.6, 0.0, 1.0);
          float knit = 0.5 + 0.5 * sin(gp.x + gp.z) * sin(gp.y * 1.3);
          dens *= mix(0.86 + 0.28 * knit, 1.0, fw);
          // у краёв дырок — распущенные петли гуще и светлее
          dens = clamp(dens + vDamage * 0.3, 0.0, 0.995);
          // закон Бера: под углом луч проходит больше нитей → края ноги темнее
          diffuseColor.a = 1.0 - pow(1.0 - dens, 1.0 / ndv);
        }`)
      .replace('#include <opaque_fragment>', `
        #ifdef USE_SHEEN
          vec3 tDiff = totalDiffuse * sheenEnergyComp;
        #else
          vec3 tDiff = totalDiffuse;
        #endif
        vec3 tSpec = outgoingLight - tDiff;
        float Acov = diffuseColor.a;
        gl_FragColor = vec4(tDiff * Acov + tSpec * mix(Acov, 1.0, uSpecKeep), Acov);`);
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
const rim = new THREE.DirectionalLight(0xbcd2ff, 2.6); rim.position.set(-1.8, 1.2, -2.2); scene.add(rim);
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
const settings = { mode: 'pull', denier: 30, strength: 1, color: 0, skirt: true };

const skinMat = skinMaterial();
const tMat = tightsMaterial();
const rungMat = new THREE.LineBasicMaterial({ color: 0x111114, transparent: true, opacity: 0.85 });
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
  tights.tearMul = settings.strength; settled = true;
  document.getElementById('loading').classList.add('hide');
  requestAnimationFrame(loop);
}

function newTights() {
  if (tights) { scene.remove(tights.mesh, tights.rungMesh); tights.geometry.dispose(); }
  tights = new Tights(M, skin, tMat, rungMat);
  tights.tearMul = settings.strength;
  scene.add(tights.mesh, tights.rungMesh);
  skin.dent.fill(0); skin.vel.fill(0);
  if (settled) { tights.tearMul = 1e9; for (let i = 0; i < 40; i++) step(); tights.tearMul = settings.strength; }
}
let settled = false;

function applyLook() {
  const dens = 1 - Math.exp(-settings.denier / 25);
  tMat.userData.uniforms.uDensity.value = dens;
  const c = COLORS[settings.color];
  tMat.color.setHex(c.c);
  tMat.sheenColor.setHex(c.sheen).multiplyScalar(0.35 + 0.5 * (1 - dens));
  rungMat.color.setHex(c.c).multiplyScalar(1.4);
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

const stats = $('#stats');
let fc = 0, acc = 0, last = performance.now();
function loop(now) {
  const t0 = performance.now();
  step();
  const ms = performance.now() - t0;
  controls.update();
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
