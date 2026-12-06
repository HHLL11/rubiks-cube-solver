// Rubik's Cube solver for make.fun rubiks-cube-solver-01.
//
// Two-phase search over three axes and their inverse views. A six-move
// reverse lookup and a joint phase-1 pruning table find routes to the
// phase-2 subgroup. A bounded search also tries moves after phase 2.
// All search budgets use node or work counts.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- geometry
// Axes: x = R(+)/L(-), y = U(+)/D(-), z = F(+)/B(-).
const CPOS = [
  [1, 1, 1], [-1, 1, 1], [-1, 1, -1], [1, 1, -1],
  [1, -1, 1], [-1, -1, 1], [-1, -1, -1], [1, -1, -1],
]; // URF UFL ULB UBR DFR DLF DBL DRB
const EPOS = [
  [1, 1, 0], [0, 1, 1], [-1, 1, 0], [0, 1, -1],
  [1, -1, 0], [0, -1, 1], [-1, -1, 0], [0, -1, -1],
  [1, 0, 1], [-1, 0, 1], [-1, 0, -1], [1, 0, -1],
]; // UR UF UL UB DR DF DL DB FR FL BL BR
const FACES = 'URFDLB';
const dirFace = (d) => (d[1] === 1 ? 'U' : d[1] === -1 ? 'D' : d[0] === 1 ? 'R' : d[0] === -1 ? 'L' : d[2] === 1 ? 'F' : 'B');
const key3 = (v) => v[0] + ',' + v[1] + ',' + v[2];
const cIndex = new Map(CPOS.map((p, i) => [key3(p), i]));
const eIndex = new Map(EPOS.map((p, i) => [key3(p), i]));

// Corner sticker directions in clockwise order seen from outside the corner,
// starting with the U/D direction. Built by rotating the U/D direction by
// -120 degrees around the corner diagonal (Rodrigues' formula).
function rot120(v, axis) {
  const a = axis.map((x) => x / Math.sqrt(3));
  const cos = -0.5, sin = -Math.sqrt(3) / 2;
  const dot = a[0] * v[0] + a[1] * v[1] + a[2] * v[2];
  const cr = [a[1] * v[2] - a[2] * v[1], a[2] * v[0] - a[0] * v[2], a[0] * v[1] - a[1] * v[0]];
  return v.map((x, i) => Math.round(x * cos + cr[i] * sin + a[i] * dot * (1 - cos)));
}
const CORDER = CPOS.map((p) => {
  const ud = [0, p[1], 0];
  const d1 = rot120(ud, p);
  const d2 = rot120(d1, p);
  return [ud, d1, d2];
});
const EPRIMARY = EPOS.map((p) => (p[1] !== 0 ? [0, p[1], 0] : [0, 0, p[2]]));
const EDIRS = EPOS.map((p) => {
  const dirs = [];
  for (let a = 0; a < 3; a++) if (p[a] !== 0) { const d = [0, 0, 0]; d[a] = p[a]; dirs.push(d); }
  return dirs;
});

// Facelet string index of the sticker at position p facing direction d.
// Face order U,R,F,D,L,B; each face read row by row from outside, U up for
// the side faces, F at the bottom of U's picture and at the top of D's.
function faceletIndex(p, d) {
  const [x, y, z] = p;
  if (d[1] === 1) return 0 * 9 + (z + 1) * 3 + (x + 1);
  if (d[1] === -1) return 3 * 9 + (1 - z) * 3 + (x + 1);
  if (d[2] === 1) return 2 * 9 + (1 - y) * 3 + (x + 1);
  if (d[2] === -1) return 5 * 9 + (1 - y) * 3 + (1 - x);
  if (d[0] === 1) return 1 * 9 + (1 - y) * 3 + (1 - z);
  return 4 * 9 + (1 - y) * 3 + (z + 1);
}

// Quarter turns as integer rotation matrices, clockwise seen from the face.
const QUARTER = [
  { axis: 1, layer: 1, m: [[0, 0, -1], [0, 1, 0], [1, 0, 0]] },   // U
  { axis: 0, layer: 1, m: [[1, 0, 0], [0, 0, 1], [0, -1, 0]] },   // R
  { axis: 2, layer: 1, m: [[0, 1, 0], [-1, 0, 0], [0, 0, 1]] },   // F
  { axis: 1, layer: -1, m: [[0, 0, 1], [0, 1, 0], [-1, 0, 0]] },  // D
  { axis: 0, layer: -1, m: [[1, 0, 0], [0, 0, -1], [0, 1, 0]] },  // L
  { axis: 2, layer: -1, m: [[0, -1, 0], [1, 0, 0], [0, 0, 1]] },  // B
];
const applyM = (m, v) => [
  m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
  m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
  m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
];

// A cubie move in "to <- from" form: cp[to] is the position whose cubie
// arrives at `to`; co[to] is the orientation it gains on the way.
function rotationMove(m, inLayer) {
  const cp = new Int8Array(8), co = new Int8Array(8), ep = new Int8Array(12), eo = new Int8Array(12);
  for (let p = 0; p < 8; p++) {
    if (!inLayer(CPOS[p])) { cp[p] = p; continue; }
    const q = cIndex.get(key3(applyM(m, CPOS[p])));
    cp[q] = p;
    const moved = key3(applyM(m, CORDER[p][0]));
    co[q] = CORDER[q].findIndex((d) => key3(d) === moved);
  }
  for (let p = 0; p < 12; p++) {
    if (!inLayer(EPOS[p])) { ep[p] = p; continue; }
    const q = eIndex.get(key3(applyM(m, EPOS[p])));
    ep[q] = p;
    eo[q] = key3(applyM(m, EPRIMARY[p])) === key3(EPRIMARY[q]) ? 0 : 1;
  }
  return { cp, co, ep, eo };
}
const identityCube = () => ({
  cp: Int8Array.from([0, 1, 2, 3, 4, 5, 6, 7]), co: new Int8Array(8),
  ep: Int8Array.from([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]), eo: new Int8Array(12),
});
function applyMove(c, mv) {
  const cp = new Int8Array(8), co = new Int8Array(8), ep = new Int8Array(12), eo = new Int8Array(12);
  for (let to = 0; to < 8; to++) { const f = mv.cp[to]; cp[to] = c.cp[f]; co[to] = (c.co[f] + mv.co[to]) % 3; }
  for (let to = 0; to < 12; to++) { const f = mv.ep[to]; ep[to] = c.ep[f]; eo[to] = (c.eo[f] + mv.eo[to]) & 1; }
  return { cp, co, ep, eo };
}
function invertCube(c) {
  const cp = new Int8Array(8), co = new Int8Array(8), ep = new Int8Array(12), eo = new Int8Array(12);
  for (let to = 0; to < 8; to++) cp[c.cp[to]] = to;
  for (let to = 0; to < 8; to++) co[to] = (3 - c.co[cp[to]]) % 3;
  for (let to = 0; to < 12; to++) ep[c.ep[to]] = to;
  for (let to = 0; to < 12; to++) eo[to] = c.eo[ep[to]];
  return { cp, co, ep, eo };
}

// 18 moves: index = face*3 + power (0 quarter, 1 half, 2 counter-quarter).
const MOVES = [];
for (let f = 0; f < 6; f++) {
  const q = QUARTER[f];
  const quarter = rotationMove(q.m, (p) => p[q.axis] === q.layer);
  let cur = identityCube();
  for (let k = 0; k < 3; k++) { cur = applyMove(cur, quarter); MOVES.push(cur); }
}
const moveFace = (m) => (m / 3) | 0;
const moveName = (m) => FACES[moveFace(m)] + ['', '2', "'"][m % 3];

// ------------------------------------------------------------------ parsing
const CHOME = CPOS.map((p) => CORDER[CPOS.indexOf(p)].map(dirFace).sort().join(''));
const EHOME = EPOS.map((p, i) => EDIRS[i].map(dirFace).sort().join(''));
function parseCube(s) {
  const cp = new Int8Array(8), co = new Int8Array(8), ep = new Int8Array(12), eo = new Int8Array(12);
  for (let p = 0; p < 8; p++) {
    const cols = CORDER[p].map((d) => s[faceletIndex(CPOS[p], d)]);
    const h = CHOME.indexOf(cols.slice().sort().join(''));
    cp[p] = h;
    co[p] = cols.findIndex((c) => c === 'U' || c === 'D');
  }
  for (let p = 0; p < 12; p++) {
    const cols = EDIRS[p].map((d) => s[faceletIndex(EPOS[p], d)]);
    const h = EHOME.indexOf(cols.slice().sort().join(''));
    ep[p] = h;
    const homeCols = EDIRS[h].map(dirFace);
    const primary = homeCols.find((c) => c === 'U' || c === 'D') ?? homeCols.find((c) => c === 'F' || c === 'B');
    const primCol = s[faceletIndex(EPOS[p], EPRIMARY[p])];
    eo[p] = primCol === primary ? 0 : 1;
  }
  return { cp, co, ep, eo };
}
const isSolved = (c) => {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
};

// --------------------------------------------------------------- coordinates
const Cnk = [[1], [1, 1], [1, 2, 1], [1, 3, 3, 1], [1, 4, 6, 4, 1], [1, 5, 10, 10, 5, 1],
  [1, 6, 15, 20, 15, 6, 1], [1, 7, 21, 35, 35, 21, 7, 1], [1, 8, 28, 56, 70, 56, 28, 8, 1],
  [1, 9, 36, 84, 126, 126, 84, 36, 9, 1], [1, 10, 45, 120, 210, 252, 210, 120, 45, 10, 1],
  [1, 11, 55, 165, 330, 462, 462, 330, 165, 55, 11, 1]];
const comb = (n, k) => (k < 0 || k > n ? 0 : n <= 11 ? Cnk[n][k] : comb(n - 1, k - 1) + comb(n - 1, k));
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];

const twistOf = (co) => { let t = 0; for (let i = 6; i >= 0; i--) t = t * 3 + co[i]; return t; };
const flipOf = (eo) => { let t = 0; for (let i = 10; i >= 0; i--) t = t * 2 + eo[i]; return t; };
function sliceOf(ep) {
  const ps = [];
  for (let p = 0; p < 12; p++) if (ep[p] >= 8) ps.push(p);
  const rank = comb(ps[0], 1) + comb(ps[1], 2) + comb(ps[2], 3) + comb(ps[3], 4);
  return 494 - rank;
}
function permRank(a, n) {
  let r = 0;
  for (let i = 0; i < n; i++) { let s = 0; for (let j = i + 1; j < n; j++) if (a[j] < a[i]) s++; r += s * FACT[n - 1 - i]; }
  return r;
}
function permUnrank(r, n) {
  const avail = Array.from({ length: n }, (_, i) => i);
  const out = new Array(n);
  for (let i = 0; i < n; i++) { const f = FACT[n - 1 - i]; const k = (r / f) | 0; r -= k * f; out[i] = avail.splice(k, 1)[0]; }
  return out;
}
const cornerOf = (cp) => permRank(cp, 8);
const udEdgeOf = (ep) => permRank(ep, 8);
const slicePermOf = (ep) => permRank([ep[8] - 8, ep[9] - 8, ep[10] - 8, ep[11] - 8], 4);

// ------------------------------------------------------------ move tables
function buildTables() {
  const twistMove = new Int16Array(2187 * 18);
  const co = new Int8Array(8);
  for (let t = 0; t < 2187; t++) {
    let x = t, sum = 0;
    for (let i = 0; i < 7; i++) { co[i] = x % 3; sum += co[i]; x = (x / 3) | 0; }
    co[7] = (3 - (sum % 3)) % 3;
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m]; let nt = 0;
      for (let i = 6; i >= 0; i--) nt = nt * 3 + ((co[mv.cp[i]] + mv.co[i]) % 3);
      twistMove[t * 18 + m] = nt;
    }
  }
  const flipMove = new Int16Array(2048 * 18);
  const eo = new Int8Array(12);
  for (let t = 0; t < 2048; t++) {
    let sum = 0;
    for (let i = 0; i < 11; i++) { eo[i] = (t >> i) & 1; sum += eo[i]; }
    eo[11] = sum & 1;
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m]; let nt = 0;
      for (let i = 10; i >= 0; i--) nt = nt * 2 + ((eo[mv.ep[i]] + mv.eo[i]) & 1);
      flipMove[t * 18 + m] = nt;
    }
  }
  const sliceMove = new Int16Array(495 * 18);
  for (let sIdx = 0; sIdx < 495; sIdx++) {
    let rank = 494 - sIdx;
    const ps = [0, 0, 0, 0];
    for (let k = 3; k >= 0; k--) { let p = k; while (comb(p + 1, k + 1) <= rank) p++; ps[k] = p; rank -= comb(p, k + 1); }
    const ep = new Int8Array(12); let u = 0, sl = 8;
    for (let p = 0; p < 12; p++) ep[p] = ps.includes(p) ? sl++ : u++;
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m]; const nep = new Int8Array(12);
      for (let to = 0; to < 12; to++) nep[to] = ep[mv.ep[to]];
      sliceMove[sIdx * 18 + m] = sliceOf(nep);
    }
  }
  const P2 = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
  const cornerMove = new Int32Array(40320 * 10);
  for (let cIdx = 0; cIdx < 40320; cIdx++) {
    const cp = permUnrank(cIdx, 8);
    for (let j = 0; j < 10; j++) {
      const mv = MOVES[P2[j]]; const ncp = new Array(8);
      for (let to = 0; to < 8; to++) ncp[to] = cp[mv.cp[to]];
      cornerMove[cIdx * 10 + j] = permRank(ncp, 8);
    }
  }
  const udMove = new Int32Array(40320 * 10);
  for (let eIdx = 0; eIdx < 40320; eIdx++) {
    const perm = permUnrank(eIdx, 8);
    const ep = Int8Array.from([...perm, 8, 9, 10, 11]);
    for (let j = 0; j < 10; j++) {
      const mv = MOVES[P2[j]]; const nep = new Array(8);
      for (let to = 0; to < 8; to++) nep[to] = ep[mv.ep[to]];
      udMove[eIdx * 10 + j] = permRank(nep, 8);
    }
  }
  const slicePermMove = new Int16Array(24 * 10);
  for (let sIdx = 0; sIdx < 24; sIdx++) {
    const perm = permUnrank(sIdx, 4);
    const ep = Int8Array.from([0, 1, 2, 3, 4, 5, 6, 7, ...perm.map((x) => x + 8)]);
    for (let j = 0; j < 10; j++) {
      const mv = MOVES[P2[j]]; const nep = new Array(4);
      for (let to = 0; to < 4; to++) nep[to] = ep[mv.ep[8 + to]] - 8;
      slicePermMove[sIdx * 10 + j] = permRank(nep, 4);
    }
  }
  return { twistMove, flipMove, sliceMove, cornerMove, udMove, slicePermMove, P2 };
}

// Pruning tables by breadth-first search from the solved coordinate.
function bfsPrune(sizeA, sizeB, moveA, moveB, nMoves) {
  const dist = new Uint8Array(sizeA * sizeB).fill(255);
  const queue = new Int32Array(sizeA * sizeB);
  let head = 0, tail = 0;
  dist[0] = 0; queue[tail++] = 0;
  while (head < tail) {
    const cur = queue[head++];
    const a = (cur / sizeB) | 0, b = cur - a * sizeB;
    const d = dist[cur] + 1;
    for (let m = 0; m < nMoves; m++) {
      const na = moveA[a * nMoves + m], nb = moveB[b * nMoves + m];
      const idx = na * sizeB + nb;
      if (dist[idx] === 255) { dist[idx] = d; queue[tail++] = idx; }
    }
  }
  return dist;
}

const T = buildTables();
const pruneTS = bfsPrune(2187, 495, T.twistMove, T.sliceMove, 18);
const pruneFS = bfsPrune(2048, 495, T.flipMove, T.sliceMove, 18);
const pruneCS = bfsPrune(40320, 24, T.cornerMove, T.slicePermMove, 10);
const pruneES = bfsPrune(40320, 24, T.udMove, T.slicePermMove, 10);
const pruneTF = bfsPrune(2187, 2048, T.twistMove, T.flipMove, 18);

function phase1Bound(t, f, s) {
  return Math.max(pruneTS[t * 495 + s], pruneFS[f * 495 + s], pruneTF[t * 2048 + f]);
}

const cornerMove18 = new Uint16Array(40320 * 18);
for (let c = 0; c < 40320; c++) {
  const cp = permUnrank(c, 8);
  for (let m = 0; m < 18; m++) {
    cornerMove18[c * 18 + m] = permRank(MOVES[m].cp.map(from => cp[from]), 8);
  }
}

const P2FACE = T.P2.map(moveFace);

// ------------------------------------------------------------------- search
// Move pruning: never repeat a face, and never play three moves on one axis
// in a row (opposite faces commute, so X Y X merges to a shorter form).
const pruned = (face, last, prev) => face === last || (last >= 0 && prev >= 0 && face % 3 === last % 3 && last % 3 === prev % 3);

function solvePhase2(corner, ud, slicePerm, maxDepth, ctx) {
  // One depth-first search bounded by maxDepth, children tried in order of
  // increasing heuristic value. The guided order reaches a solution without
  // first proving every shorter length impossible, which is far cheaper
  // than iterative deepening here; the caller tightens maxDepth as the
  // best total improves, so later leaves search under a stricter bound.
  const limit = Math.min(maxDepth, 18);
  const lb = Math.max(pruneCS[corner * 24 + slicePerm], pruneES[ud * 24 + slicePerm]);
  if (lb > limit) return null;
  const path = [];
  const dfs = (c, e, s, rem, last, prev) => {
    if (ctx.abort) return false;
    if (++ctx.nodes > ctx.budget) { ctx.abort = true; return false; }
    if (c === 0 && e === 0 && s === 0) return true;
    if (rem === 0) return false;
    const depth = path.length;
    const order = p2Ord[depth], childH = p2H[depth];
    const oc = p2C[depth], oe = p2E[depth], os = p2S[depth];
    let n = 0;
    for (let j = 0; j < 10; j++) {
      const f = P2FACE[j];
      if (pruned(f, last, prev)) continue;
      const nc = T.cornerMove[c * 10 + j], ne = T.udMove[e * 10 + j], ns = T.slicePermMove[s * 10 + j];
      const h = Math.max(pruneCS[nc * 24 + ns], pruneES[ne * 24 + ns]);
      if (h > rem - 1) continue;
      order[n] = j; childH[n] = h; oc[n] = nc; oe[n] = ne; os[n] = ns; n++;
    }
    // Insertion sort of the few surviving moves by heuristic value.
    for (let i = 1; i < n; i++) {
      const oj = order[i], oh = childH[i], ocv = oc[i], oev = oe[i], osv = os[i];
      let k = i - 1;
      while (k >= 0 && childH[k] > oh) {
        order[k + 1] = order[k]; childH[k + 1] = childH[k]; oc[k + 1] = oc[k]; oe[k + 1] = oe[k]; os[k + 1] = os[k]; k--;
      }
      order[k + 1] = oj; childH[k + 1] = oh; oc[k + 1] = ocv; oe[k + 1] = oev; os[k + 1] = osv;
    }
    for (let i = 0; i < n; i++) {
      const j = order[i];
      path.push(T.P2[j]);
      if (dfs(oc[i], oe[i], os[i], rem - 1, P2FACE[j], last)) return true;
      path.pop();
      if (ctx.abort) return false;
    }
    return false;
  };
  if (dfs(corner, ud, slicePerm, limit, -1, -1)) return path.slice();
  return null;
}

// Per-depth scratch for phase-2 move ordering (depth never exceeds 18).
const p2Ord = Array.from({ length: 19 }, () => new Int8Array(10));
const p2H = Array.from({ length: 19 }, () => new Int8Array(10));
const p2C = Array.from({ length: 19 }, () => new Int32Array(10));
const p2E = Array.from({ length: 19 }, () => new Int32Array(10));
const p2S = Array.from({ length: 19 }, () => new Int16Array(10));

// One two-phase search on cube `root`; improves ctx.best / ctx.solution.
// Used as the quick upper-bound pass.
function searchView(root, ctx, firstOnly = false) {
  const t0 = twistOf(root.co), f0 = flipOf(root.eo), s0 = sliceOf(root.ep);
  const hRoot = Math.max(pruneTS[t0 * 495 + s0], pruneFS[f0 * 495 + s0]);
  const path = [];
  const leaf = (d1) => {
    let cube = root;
    for (const m of path) cube = applyMove(cube, MOVES[m]);
    const c = cornerOf(cube.cp), e = udEdgeOf(cube.ep), s = slicePermOf(cube.ep);
    const lb2 = Math.max(pruneCS[c * 24 + s], pruneES[e * 24 + s]);
    if (d1 + lb2 >= ctx.best) return;
    let sol2 = solvePhase2(c, e, s, ctx.best - d1 - 1, ctx);
    for (let retry = 0; !firstOnly && retry < 3 && sol2 !== null && sol2.length > lb2 && !ctx.abort; retry++) {
      const shorter = solvePhase2(c, e, s, sol2.length - 1, ctx);
      if (shorter === null) break;
      sol2 = shorter;
    }
    if (sol2 !== null && d1 + sol2.length < ctx.best) {
      ctx.best = d1 + sol2.length;
      ctx.solution = path.concat(sol2);
      if (firstOnly) ctx.abort = true;
    }
  };
  const dfs = (t, f, s, depth, d1, last, prev) => {
    if (ctx.abort) return;
    if (++ctx.nodes > ctx.budget) { ctx.abort = true; return; }
    if (depth === d1) { if (t === 0 && f === 0 && s === 0) leaf(d1); return; }
    const h = Math.max(pruneTS[t * 495 + s], pruneFS[f * 495 + s]);
    if (h > d1 - depth) return;
    for (let m = 0; m < 18; m++) {
      const face = moveFace(m);
      if (pruned(face, last, prev)) continue;
      path.push(m);
      dfs(T.twistMove[t * 18 + m], T.flipMove[f * 18 + m], T.sliceMove[s * 18 + m], depth + 1, d1, face, last);
      path.pop();
      if (ctx.abort) return;
    }
  };
  for (let d1 = hRoot; d1 <= 12 && d1 < ctx.best; d1++) {
    dfs(t0, f0, s0, 0, d1, -1, -1);
    if (ctx.abort) return;
  }
}

// Within one phase, commuting opposite faces need only one order.
const canonical = (face, last) => face !== last && face !== last - 3;
const PHASE2_CHILDREN = Array.from({ length: 7 }, (_, i) =>
  T.P2.map((_, j) => j).filter(j => canonical(P2FACE[j], i - 1)));

function phase2Optimal(corner, ud, slicePerm, limit, ctx) {
  const lb = Math.max(pruneCS[corner * 24 + slicePerm], pruneES[ud * 24 + slicePerm]);
  const path = [];
  const dfs = (c, e, s, rem, last) => {
    if (++ctx.nodes > ctx.budget) { ctx.abort = true; return false; }
    if (rem === 0) return c === 0 && e === 0 && s === 0;
    const children = PHASE2_CHILDREN[last + 1];
    for (let k = 0; k < children.length; k++) {
      const j = children[k];
      const nc = T.cornerMove[c * 10 + j], ne = T.udMove[e * 10 + j], ns = T.slicePermMove[s * 10 + j];
      if (pruneCS[nc * 24 + ns] >= rem || pruneES[ne * 24 + ns] >= rem) continue;
      path.push(T.P2[j]);
      if (dfs(nc, ne, ns, rem - 1, P2FACE[j])) return true;
      path.pop();
      if (ctx.abort) return false;
    }
    return false;
  };
  for (let d = lb; d <= limit; d++) {
    if (dfs(corner, ud, slicePerm, d, -1)) return path;
    if (ctx.abort) break;
  }
  return null;
}

// Whole-cube rotations used to relabel the phase-1 axis.
const ROT_X = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]; // y -> z, z -> -y
const ROT_Z = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]; // x -> y, y -> -x
const FACE_DIR = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];
function faceMap(m) {
  return FACE_DIR.map((d) => {
    const r = applyM(m, d);
    return FACE_DIR.findIndex((x) => key3(x) === key3(r));
  });
}
const VIEWS = [
  { rot: null, inv: false },
  { rot: null, inv: true },
  { rot: ROT_X, inv: false },
  { rot: ROT_X, inv: true },
  { rot: ROT_Z, inv: false },
  { rot: ROT_Z, inv: true },
].map((v) => {
  if (!v.rot) return { ...v, elem: null, back: [0, 1, 2, 3, 4, 5] };
  const elem = rotationMove(v.rot, () => true);
  return { ...v, elem, back: faceMap(v.rot) };
});

function viewCubeOf(root, view) {
  let cube = view.inv ? invertCube(root) : root;
  if (view.elem) {
    const elemInv = invertCube(view.elem);
    cube = applyMove(applyMove(view.elem, cube), elemInv);
  }
  return cube;
}

function mapBack(view, sol) {
  let out = sol.map((m) => view.back[moveFace(m)] * 3 + (m % 3));
  if (view.inv) out = out.slice().reverse().map((m) => moveFace(m) * 3 + [2, 1, 0][m % 3]);
  return out;
}

const PHASE1_CHILDREN = Array.from({ length: 7 }, (_, i) =>
  MOVES.map((_, m) => m).filter(m => canonical(moveFace(m), i - 1)));
const MOVES_INVERSE = MOVES.map((_, m) => moveFace(m) * 3 + 2 - m % 3);
const SUFFIX_DEPTH = 6;

function phase1Key(t, f, s) {
  return (t * 2048 + f) * 495 + s;
}

// Store all six-move suffixes in insertion order within each projection.
const suffixKeys = new Uint32Array(1 << 21);
const suffixHeads = new Uint32Array(suffixKeys.length);
const suffixCodes = new Uint32Array(1 << 22);
const suffixNext = new Uint32Array(suffixCodes.length);
function suffixSlot(key) {
  let index = phase1Hash(key) & (suffixKeys.length - 1);
  while (suffixKeys[index] !== 0 && suffixKeys[index] !== key) index = (index + 1) & (suffixKeys.length - 1);
  return index;
}
{
  let size = 0;
  const walk = (t, f, s, depth, first, code) => {
    if (depth === SUFFIX_DEPTH) {
      const key = phase1Key(t, f, s) + 1;
      const slot = suffixSlot(key);
      suffixKeys[slot] = key;
      suffixCodes[++size] = code;
      suffixNext[size] = suffixHeads[slot];
      suffixHeads[slot] = size;
      return;
    }
    for (let m = 17; m >= 0; m--) {
      const face = moveFace(m);
      if (depth === 0 ? T.P2.includes(m) : !canonical(first, face)) continue;
      const inverse = MOVES_INVERSE[m];
      walk(T.twistMove[t * 18 + inverse], T.flipMove[f * 18 + inverse],
        T.sliceMove[s * 18 + inverse], depth + 1, face, (code << 5) | m);
    }
  };
  walk(0, 0, 0, 0, -1, 0);
}
function phase1Hash(key) {
  const hash = Math.imul(key ^ (key >>> 16), 0x7feb352d);
  return hash ^ (hash >>> 15);
}

// Canonicalize the slice and flip projection under the 16 symmetries
// preserving the U/D axis. The corner twist breaks any remaining ties.
function buildPhase1Near() {
  const transforms = [];
  for (const handedness of [1, -1]) {
    for (const ySign of [1, -1]) {
      for (let turn = 0; turn < 4; turn++) {
        const transform = ([x, y, z]) => {
          x *= handedness;
          for (let i = 0; i < turn; i++) [x, z] = [z, -x];
          return [x, y * ySign, z];
        };
        transforms.push({
          corner: CPOS.map(p => cIndex.get(key3(transform(p)))),
          edge: EPOS.map(p => eIndex.get(key3(transform(p)))),
          twistSign: handedness * ySign,
          swapPrimary: turn & 1,
        });
      }
    }
  }
  const twistSym = new Uint16Array(2187 * 16);
  const flipSym = new Uint16Array(2048 * 16);
  const sliceSym = new Uint16Array(495 * 16);
  const sliceMask = new Uint16Array(495);
  for (let s = 0; s < 495; s++) {
    let rank = 494 - s;
    const positions = [];
    for (let k = 4; k >= 1; k--) {
      let p = k - 1;
      while (comb(p + 1, k) <= rank) p++;
      rank -= comb(p, k);
      positions.push(p);
      sliceMask[s] |= 1 << p;
    }
    for (let i = 0; i < 16; i++) {
      const ps = positions.map(p => transforms[i].edge[p]).sort((a, b) => a - b);
      sliceSym[s * 16 + i] = 494 - comb(ps[0], 1) - comb(ps[1], 2) - comb(ps[2], 3) - comb(ps[3], 4);
    }
  }
  const co = new Uint8Array(8), mapped = new Uint8Array(8);
  for (let t = 0; t < 2187; t++) {
    let rest = t, sum = 0;
    for (let c = 0; c < 7; c++) {
      co[c] = rest % 3;
      sum += co[c];
      rest = (rest / 3) | 0;
    }
    co[7] = (3 - sum % 3) % 3;
    for (let i = 0; i < 16; i++) {
      const { corner, twistSign } = transforms[i];
      for (let c = 0; c < 8; c++) mapped[corner[c]] = twistSign === 1 ? co[c] : (3 - co[c]) % 3;
      twistSym[t * 16 + i] = twistOf(mapped);
    }
  }
  for (let f = 0; f < 2048; f++) {
    let parity = 0;
    for (let e = 0; e < 11; e++) parity ^= (f >>> e) & 1;
    const allFlips = f | (parity << 11);
    for (let i = 0; i < 16; i++) {
      let nf = 0;
      for (let e = 0; e < 12; e++) nf |= ((allFlips >>> e) & 1) << transforms[i].edge[e];
      flipSym[f * 16 + i] = nf & 2047;
    }
  }
  const inverse = transforms.map(({ edge }) => transforms.findIndex(other => edge.every((e, p) => other.edge[e] === p)));
  const sfBase = new Int32Array(495 * 2048).fill(-1);
  const sfTwistOffset = new Int32Array(sfBase.length);
  const representatives = [];
  const twistMaps = [];
  const offsetByTransform = new Map();
  const orbit = new Uint32Array(16);
  for (let sf = 0; sf < sfBase.length; sf++) {
    if (sfBase[sf] >= 0) continue;
    const s = sf >>> 11, f = sf & 2047;
    let stabilizers = 0;
    for (let i = 0; i < 16; i++) {
      const ns = sliceSym[s * 16 + i];
      // A 90-degree rotation swaps the primary sticker on slice edges
      // and slice positions. The two swaps cancel when both apply.
      const flipCorrection = transforms[i].swapPrimary ? (sliceMask[ns] ^ sliceMask[0]) & 2047 : 0;
      orbit[i] = ns * 2048 + (flipSym[f * 16 + i] ^ flipCorrection);
      if (orbit[i] === sf) stabilizers |= 1 << i;
    }
    const base = representatives.length * 2187;
    representatives.push(sf);
    for (let i = 0; i < 16; i++) {
      const other = orbit[i];
      if (sfBase[other] >= 0) continue;
      sfBase[other] = base;
      const transform = inverse[i];
      const signature = stabilizers * 16 + transform;
      let offset = offsetByTransform.get(signature);
      if (offset === undefined) {
        offset = twistMaps.length;
        offsetByTransform.set(signature, offset);
        for (let t = 0; t < 2187; t++) {
          const rt = twistSym[t * 16 + transform];
          let min = rt;
          for (let j = 0; j < 16; j++) if (stabilizers & (1 << j)) min = Math.min(min, twistSym[rt * 16 + j]);
          twistMaps.push(min);
        }
      }
      sfTwistOffset[other] = offset;
    }
  }
  const canonicalTwist = Uint16Array.from(twistMaps);
  const repBase = new Int32Array(representatives.length * 18);
  const repTwistOffset = new Int32Array(repBase.length);
  for (let i = 0; i < representatives.length; i++) {
    const sf = representatives[i], s = sf >>> 11, f = sf & 2047;
    for (let m = 0; m < 18; m++) {
      const next = T.sliceMove[s * 18 + m] * 2048 + T.flipMove[f * 18 + m];
      repBase[i * 18 + m] = sfBase[next];
      repTwistOffset[i * 18 + m] = sfTwistOffset[next];
    }
  }

  const near = new Uint32Array(Math.ceil(representatives.length * 2187 / 32));
  const radius = 9;
  const layers = [];
  let frontier = [0];
  near[0] = 1;
  for (let depth = 1; depth <= radius; depth++) {
    const next = [];
    for (const state of frontier) {
      const rep = (state / 2187) | 0, t = state - rep * 2187;
      const offset = rep * 18;
      for (let m = 0; m < 18; m++) {
        const nt = T.twistMove[t * 18 + m];
        const nk = repBase[offset + m] + canonicalTwist[repTwistOffset[offset + m] + nt];
        const bit = 1 << (nk & 31), word = nk >>> 5;
        if (near[word] & bit) continue;
        near[word] |= bit;
        if (depth < radius) next.push(nk);
      }
    }
    frontier = next;
    if (depth >= 7) layers[depth] = depth === radius ? near : near.slice();
  }
  return { sfBase, sfTwistOffset, canonicalTwist, layers, radius };
}
const phase1Near = buildPhase1Near();
function phase1Reachable(t, f, s, remaining) {
  const { sfBase, sfTwistOffset, canonicalTwist, layers } = phase1Near;
  const sf = s * 2048 + f;
  const key = sfBase[sf] + canonicalTwist[sfTwistOffset[sf] + t];
  return (layers[remaining][key >>> 5] & (1 << (key & 31))) !== 0;
}

function collectLeaves(cube0, vi, d1, ctx, out, workCap) {
  const t = twistOf(cube0.co), f = flipOf(cube0.eo), s = sliceOf(cube0.ep);
  if (phase1Bound(t, f, s) > d1 ||
      (d1 >= 7 && d1 <= phase1Near.radius && !phase1Reachable(t, f, s, d1))) return;
  const TM = T.twistMove, FM = T.flipMove, SM = T.sliceMove;
  const path = new Array(d1);
  const epA = new Uint8Array(12), epB = new Uint8Array(12);
  const prefixEdges = new Uint8Array(12);
  let work = 0;
  const cut = d1 - SUFFIX_DEPTH;
  let prefixReady = false;

  const complete = (suffix, cc) => {
    if (!prefixReady) {
      epA.set(cube0.ep);
      let src = epA, dst = epB;
      for (let depth = 0; depth < cut; depth++) {
        const mv = MOVES[path[depth]].ep;
        for (let to = 0; to < 12; to++) dst[to] = src[mv[to]];
        const tmp = src; src = dst; dst = tmp;
      }
      prefixEdges.set(src);
      prefixReady = true;
    }
    epA.set(prefixEdges);
    let src = epA, dst = epB;
    for (let depth = cut; depth < d1; depth++) {
      const m = suffix & 31;
      suffix >>>= 5;
      path[depth] = m;
      cc = cornerMove18[cc * 18 + m];
      const mv = MOVES[m].ep;
      for (let to = 0; to < 12; to++) dst[to] = src[mv[to]];
      const tmp = src; src = dst; dst = tmp;
    }
    const sp = slicePermOf(src);
    const cornerBound = pruneCS[cc * 24 + sp];
    if (d1 + cornerBound >= ctx.best) return;
    const e = udEdgeOf(src);
    const lb2 = Math.max(cornerBound, pruneES[e * 24 + sp]);
    if (d1 + lb2 < ctx.best) out.push({ vi, d1, path: path.slice(), c: cc, e, sp, lb2 });
  };

  const dfs = (t, f, s, cc, depth, last) => {
    work++;
    if (depth === cut) {
      const slot = suffixSlot(phase1Key(t, f, s) + 1);
      prefixReady = false;
      for (let index = suffixHeads[slot]; index !== 0; index = suffixNext[index]) {
        if (work++ >= workCap) return;
        const suffix = suffixCodes[index];
        if (canonical(moveFace(suffix & 31), last)) complete(suffix, cc);
      }
      return;
    }
    const rem = d1 - depth - 1;
    const tOffset = t * 18, fOffset = f * 18, sOffset = s * 18, cOffset = cc * 18;
    const children = PHASE1_CHILDREN[last + 1];
    for (let j = 0; j < children.length; j++) {
      const m = children[j];
      const nt = TM[tOffset + m], nf = FM[fOffset + m], ns = SM[sOffset + m];
      if (rem >= 7 && rem <= phase1Near.radius) {
        if (!phase1Reachable(nt, nf, ns, rem)) continue;
      } else if (pruneTS[nt * 495 + ns] > rem || pruneFS[nf * 495 + ns] > rem ||
                 pruneTF[nt * 2048 + nf] > rem) continue;
      path[depth] = m;
      dfs(nt, nf, ns, cornerMove18[cOffset + m], depth + 1, moveFace(m));
      if (work >= workCap) return;
    }
  };

  dfs(t, f, s, cornerOf(cube0.cp), 0, -1);
}

const REVERSE_CHILDREN = Array.from({ length: 7 }, (_, i) =>
  MOVES.map((_, m) => m).filter(m => i === 0 || canonical(i - 1, moveFace(m))));
const TAIL_STARTS = REVERSE_CHILDREN.map(children => children.filter(m => !T.P2.includes(m)));

function solveCube(root) {
  if (isSolved(root)) return [];
  const ctx = { best: 100, solution: null };
  const viewCubes = VIEWS.map((v) => viewCubeOf(root, v));
  // Pass A: quick upper bound from the guided two-phase search.
  const ubPerView = 60000;
  for (let vi = 0; vi < VIEWS.length; vi++) {
    const viewCtx = { best: ctx.best, solution: null, nodes: 0, budget: ubPerView, abort: false };
    searchView(viewCubes[vi], viewCtx);
    if (viewCtx.solution !== null && viewCtx.best < ctx.best) {
      ctx.best = viewCtx.best;
      ctx.solution = mapBack(VIEWS[vi], viewCtx.solution);
    }
  }
  // Reserve a first-solution search for inputs where the bounded upper
  // bound passes found no answer.
  if (ctx.solution === null) {
    const fallback = { best: ctx.best, solution: null, nodes: 0, budget: Infinity, abort: false };
    searchView(root, fallback, true);
    if (fallback.solution === null) throw new Error('No solution for cube');
    ctx.solution = simplify(fallback.solution);
    ctx.best = ctx.solution.length;
  }

  const p2Ctx = { nodes: 0, budget: 1450000, abort: false };
  function finishLeaves(leaves, tailLength) {
    leaves.sort((a, b) => a.lb2 - b.lb2);
    for (const leaf of leaves) {
      const remaining = ctx.best - leaf.d1 - tailLength - 1;
      if (leaf.lb2 > remaining || p2Ctx.abort) break;
      const sol2 = phase2Optimal(leaf.c, leaf.e, leaf.sp, remaining, p2Ctx);
      if (sol2 === null) continue;
      const solution = simplify(leaf.path.concat(sol2, leaf.tail ?? []));
      ctx.best = solution.length;
      ctx.solution = mapBack(VIEWS[leaf.vi], solution);
    }
  }

  // Enumerate endings backwards. Left multiplication shifts the target
  // so that a solution from the shifted cube can append the same ending.
  const tail = new Array(4);
  const shifted = Array.from({ length: tail.length }, identityCube);

  function searchSplit(d1, tailLength, workCap) {
    if (p2Ctx.abort || d1 + tailLength + 2 >= ctx.best) return;
    const leaves = [];
    const collectCtx = { best: ctx.best - tailLength };
    const walk = (cube, remaining, face, vi) => {
      if (remaining === 0) {
        const start = leaves.length;
        collectLeaves(cube, vi, d1, collectCtx, leaves, workCap);
        if (tailLength && leaves.length > start) {
          const ending = tail.slice(0, tailLength);
          for (let i = start; i < leaves.length; i++) leaves[i].tail = ending;
        }
        return;
      }
      const children = (remaining === 1 ? TAIL_STARTS : REVERSE_CHILDREN)[face + 1];
      const next = shifted[remaining - 1];
      for (let j = 0; j < children.length; j++) {
        const m = children[j];
        const move = MOVES[m];
        for (let p = 0; p < 8; p++) {
          const from = cube.cp[p];
          next.cp[p] = move.cp[from];
          next.co[p] = (move.co[from] + cube.co[p]) % 3;
        }
        for (let p = 0; p < 12; p++) {
          const from = cube.ep[p];
          next.ep[p] = move.ep[from];
          next.eo[p] = move.eo[from] ^ cube.eo[p];
        }
        tail[remaining - 1] = m;
        walk(next, remaining - 1, moveFace(m), vi);
      }
    };
    for (let vi = 0; vi < VIEWS.length; vi++) walk(viewCubes[vi], tailLength, -1, vi);
    finishLeaves(leaves, tailLength);
  }

  // Search short prefixes and endings before the more expensive splits.
  for (let d1 = 6; d1 <= 11; d1++) searchSplit(d1, 0, 60000);
  for (let d1 = 6; d1 <= 11; d1++) searchSplit(d1, 1, 5000);
  for (let d1 = 6; d1 <= 10; d1++) searchSplit(d1, 2, 1350);
  for (let d1 = 6; d1 <= 9; d1++) searchSplit(d1, 3, 300);
  searchSplit(12, 0, 108000);
  searchSplit(12, 1, 7800);
  if (ctx.best >= 18) searchSplit(13, 0, 198000);
  searchSplit(11, 2, 1500);
  if (ctx.best >= 19) searchSplit(10, 4, 36);
  return ctx.solution;
}

// Merge neighbouring turns of one face (and across a commuting opposite
// face) until the sequence is stable; this only shortens it.
function simplify(moves) {
  let cur = moves.slice();
  let changed = true;
  const mergePow = (a, b) => ((a + 1 + b + 1) % 4) - 1; // powers 0,1,2 -> turns 1,2,3
  while (changed) {
    changed = false;
    const out = [];
    for (const m of cur) {
      const last = out[out.length - 1];
      if (last !== undefined && moveFace(last) === moveFace(m)) {
        out.pop();
        const p = mergePow(last % 3, m % 3);
        if (p >= 0) out.push(moveFace(m) * 3 + p);
        changed = true;
      } else out.push(m);
    }
    cur = out;
    for (let i = 0; i + 2 < cur.length; i++) {
      const a = cur[i], b = cur[i + 1], c = cur[i + 2];
      if (moveFace(a) === moveFace(c) && moveFace(b) % 3 === moveFace(a) % 3 && moveFace(b) !== moveFace(a)) {
        const p = mergePow(a % 3, c % 3);
        const repl = p >= 0 ? [moveFace(a) * 3 + p, b] : [b];
        cur = cur.slice(0, i).concat(repl, cur.slice(i + 3));
        changed = true;
        break;
      }
    }
  }
  return cur;
}

// ----------------------------------------------------------------------- io
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const facelets = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
  const solution = simplify(solveCube(parseCube(facelets)));
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), solution.map(moveName).join(' ') + '\n');
}
