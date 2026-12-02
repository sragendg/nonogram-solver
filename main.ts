// Nonogram solver for make.fun nonogram-solver-01.
//
// Approach:
//  - Exact line solving by DP (boolean reachability) iterated to a fixed point,
//    with dirty-line incremental propagation and a per-line result cache.
//  - Counting DP per line gives placement totals and per-cell filled/empty counts
//    (marginals); cached and refreshed lazily for lines that changed.
//  - Depth-first search over the line solver with a trail for undo:
//      * probing: try both values of the most confident cells, apply exact
//        deductions (contradiction forces the other value; cells both trials
//        agree on are set),
//      * branching: if some line has few placements left, branch on its whole
//        placements; otherwise branch on the most confident cell (combined
//        row+column marginals), majority value first,
//      * restarts with a seeded PRNG (seed derived from the puzzle text, so two
//        runs agree byte for byte) and growing attempt budgets.
//  - Large sparse puzzles (where line solving settles almost nothing at the
//    root) are attacked with belief propagation: per-cell log-odds messages
//    between row and column line factors, each line's weighted marginals
//    computed by a rescaled float DP, damped and clamped, iterated to near
//    convergence. Confident cells are then fixed in batches (decimation),
//    each batch checked for consistency by exact propagation (a batch that
//    contradicts is halved and retried), with BP re-run between batches.
//    Finally the exact DFS finishes the remaining cells from those givens,
//    branching on the most confident remaining cell, majority value first.
//    If the givens ever prove unsatisfiable, the least confident ones are
//    dropped and the finish retried; as a last resort the plain exact search
//    runs as before.
//  - Budgets are counted in search nodes, probes and BP iterations, never the
//    clock, so the output is deterministic. A puzzle that cannot be solved
//    within its budget is answered with its propagated partial grid (unknown
//    cells empty), which is valid format and scores 0 rather than
//    invalidating the run.
//
// I/O follows the kit starter: MAKEFUN_INPUT_DIR (default /input) holds one
// directory per instance id with puzzle.txt; solution.txt is written to the
// matching directory under MAKEFUN_OUTPUT_DIR (default /output).

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
const CAP = 1e15;

// ---------------------------------------------------------------------------
// Line analysis
// ---------------------------------------------------------------------------

// Boolean line solver: writes forced cells into `out` (UNKNOWN where not forced).
// Returns false when no placement fits. Allocation-free via scratch `sc`.
function solveLineBool(line, clue, out, sc) {
  const L = line.length;
  const k = clue.length;
  const { fwd, bwd, emptyPref, filledPref, canEmpty, fillMark } = sc;
  emptyPref[0] = 0;
  filledPref[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
  const noFilled = (a, b) => filledPref[b] - filledPref[a] === 0;
  const W = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 0; i <= L; i++) {
      let ok = i > 0 && line[i - 1] !== FILLED && fwd[j * W + i - 1] === 1;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (s === 0) ok = j === 1;
          else ok = line[s - 1] !== FILLED && fwd[(j - 1) * W + s - 1] === 1;
        }
      }
      fwd[j * W + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W + L] !== 1) return false;
  for (let i = 0; i <= L; i++) bwd[k * W + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L; i >= 0; i--) {
      let ok = i < L && line[i] !== FILLED && bwd[j * W + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (e === L) ok = bwd[(j + 1) * W + L] === 1;
          else ok = line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
        }
      }
      bwd[j * W + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) {
      canEmpty[c] = 0;
      continue;
    }
    let ce = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] === 1 && bwd[j * W + c + 1] === 1) {
        ce = 1;
        break;
      }
    }
    canEmpty[c] = ce;
  }
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      let left;
      if (s === 0) left = j === 0;
      else left = line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      let right;
      if (e === L) right = bwd[(j + 1) * W + L] === 1;
      else right = line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Counting line analysis: placement total + per-cell filled/empty counts (capped).
function analyzeLine(line, clue, sc) {
  const L = line.length;
  const k = clue.length;
  const { P, Q, emptyPref, filledPref, filledCount, emptyCount } = sc;
  const W = L + 1;
  emptyPref[0] = 0;
  filledPref[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
  const noFilled = (a, b) => filledPref[b] - filledPref[a] === 0;
  for (let i = 0; i <= L; i++) P[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 0; i <= L; i++) {
      let v = 0;
      if (i > 0 && line[i - 1] !== FILLED) v += P[j * W + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (s === 0) v += j === 1 ? 1 : 0;
        else if (line[s - 1] !== FILLED) v += P[(j - 1) * W + s - 1];
      }
      P[j * W + i] = v > CAP ? CAP : v;
    }
  }
  const total = P[k * W + L];
  if (total === 0) return { ok: false, total: 0 };
  for (let i = 0; i <= L; i++) Q[k * W + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L; i >= 0; i--) {
      let v = 0;
      if (i < L && line[i] !== FILLED) v += Q[j * W + i + 1];
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (e === L) v += Q[(j + 1) * W + L];
        else if (line[e] !== FILLED) v += Q[(j + 1) * W + e + 1];
      }
      Q[j * W + i] = v > CAP ? CAP : v;
    }
  }
  filledCount.fill(0, 0, L);
  emptyCount.fill(0, 0, L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    let ec = 0;
    for (let j = 0; j <= k; j++) {
      ec += P[j * W + c] * Q[j * W + c + 1];
      if (ec > CAP) {
        ec = CAP;
        break;
      }
    }
    emptyCount[c] = ec;
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      let left;
      if (s === 0) left = j === 0 ? 1 : 0;
      else left = line[s - 1] !== FILLED ? P[j * W + s - 1] : 0;
      if (left === 0) continue;
      const e = s + len;
      let right;
      if (e === L) right = Q[(j + 1) * W + L];
      else right = line[e] !== FILLED ? Q[(j + 1) * W + e + 1] : 0;
      if (right === 0) continue;
      const add = left * right;
      for (let c = s; c < e; c++) filledCount[c] = Math.min(CAP, filledCount[c] + add);
    }
  }
  return { ok: true, total };
}

// Enumerate placements of `clue` in `line` consistent with known cells, up to `limit`.
// Each placement is a Uint8Array of FILLED/EMPTY of length L.
function enumeratePlacements(line, clue, limit) {
  const L = line.length;
  const k = clue.length;
  const out = [];
  const cells = new Int8Array(L).fill(EMPTY);
  const rec = (j, pos) => {
    if (out.length >= limit) return;
    if (j === k) {
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
      out.push(Uint8Array.from(cells));
      return;
    }
    const len = clue[j];
    // remaining minimum length for blocks j..k-1
    let restMin = 0;
    for (let t = j; t < k; t++) restMin += clue[t] + 1;
    restMin -= 1;
    for (let s = pos; s + restMin <= L; s++) {
      let ok = true;
      for (let i = pos; i < s; i++) if (line[i] === FILLED) { ok = false; break; }
      if (!ok) break;
      for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { ok = false; break; }
      if (!ok) continue;
      if (s + len < L && line[s + len] === FILLED) continue;
      for (let i = s; i < s + len; i++) cells[i] = FILLED;
      rec(j + 1, s + len + 1);
      for (let i = s; i < s + len; i++) cells[i] = EMPTY;
      if (out.length >= limit) return;
    }
  };
  rec(0, 0);
  return out;
}

function makeScratch(maxL, maxK) {
  const W = maxL + 1;
  return {
    fwd: new Uint8Array((maxK + 1) * W),
    bwd: new Uint8Array((maxK + 1) * W),
    P: new Float64Array((maxK + 1) * W),
    Q: new Float64Array((maxK + 1) * W),
    emptyPref: new Int32Array(maxL + 1),
    filledPref: new Int32Array(maxL + 1),
    canEmpty: new Uint8Array(maxL),
    fillMark: new Int32Array(maxL + 1),
    filledCount: new Float64Array(maxL),
    emptyCount: new Float64Array(maxL),
  };
}

// ---------------------------------------------------------------------------
// Belief propagation (for large sparse puzzles)
//
// Each cell carries two log-odds messages: from its row factor and from its
// column factor. A line update computes the line's weighted placement
// marginals (weights from the perpendicular messages) with a float DP that
// rescales every DP row, then writes the new messages (the cell's own
// incoming weight excluded, as BP requires). Messages are damped and clamped
// to +-BP_CLAMP. Everything is counted in iterations; no randomness, no clock.
// ---------------------------------------------------------------------------

const BP_CLAMP = 10;

function makeBPScratch(maxL, maxK) {
  const W = maxL + 1;
  return {
    P: new Float64Array((maxK + 1) * W),
    Q: new Float64Array((maxK + 1) * W),
    wF: new Float64Array(maxL),
    wE: new Float64Array(maxL),
    spanF: new Float64Array(maxL + 1),
    LP: new Float64Array(maxK + 1),
    LQ: new Float64Array(maxK + 1),
    scaleE: new Float64Array(maxK + 1),
    scaleF: new Float64Array(maxK + 1),
    F: new Float64Array(maxL),
    E: new Float64Array(maxL),
    logRatio: new Float64Array(maxL),
    lo: new Float64Array(maxL),
    fx: new Uint8Array(maxL),
  };
}

// Weighted line marginals: writes log(F[c]/E[c]) into sc.logRatio (length L).
// lo[c] is the perpendicular log-odds for cell c; fixed[c] is UNKNOWN/FILLED/EMPTY.
// Returns false when no placement fits the fixed cells.
function lineLogRatio(clue, lo, fixed, sc) {
  const L = lo.length;
  const k = clue.length;
  const W = L + 1;
  const { P, Q, wF, wE, spanF, LP, LQ, scaleE, scaleF, F, E, logRatio } = sc;
  for (let i = 0; i < L; i++) {
    let v = lo[i];
    if (v > BP_CLAMP) v = BP_CLAMP;
    else if (v < -BP_CLAMP) v = -BP_CLAMP;
    if (fixed[i] === FILLED) {
      wF[i] = 1;
      wE[i] = 0;
    } else if (fixed[i] === EMPTY) {
      wF[i] = 0;
      wE[i] = 1;
    } else if (v >= 0) {
      wF[i] = 1;
      wE[i] = Math.exp(-v);
    } else {
      wF[i] = Math.exp(v);
      wE[i] = 1;
    }
  }
  const computeSpan = (len) => {
    for (let s = 0; s + len <= L; s++) {
      if (s % 16 === 0 || wF[s - 1] === 0) {
        let p = 1;
        for (let t = s; t < s + len; t++) p *= wF[t];
        spanF[s] = p;
      } else {
        spanF[s] = (spanF[s - 1] * wF[s + len - 1]) / wF[s - 1];
      }
    }
  };
  // forward DP, rescaled per row; LP[j] = log of the cumulative scale of row j
  let cumLog = 0;
  for (let i = 0; i <= L; i++) P[i] = i === 0 ? 1 : P[i - 1] * wE[i - 1];
  {
    let m = 0;
    for (let i = 0; i <= L; i++) if (P[i] > m) m = P[i];
    if (m === 0) return false;
    for (let i = 0; i <= L; i++) P[i] /= m;
    cumLog += Math.log(m);
    LP[0] = cumLog;
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    computeSpan(len);
    for (let i = 0; i <= L; i++) {
      let v = 0;
      if (i > 0) v += P[j * W + i - 1] * wE[i - 1];
      const s = i - len;
      if (s >= 0) {
        const base = s === 0 ? (j === 1 ? 1 : 0) : P[(j - 1) * W + s - 1] * wE[s - 1];
        v += base * spanF[s];
      }
      P[j * W + i] = v;
    }
    let m = 0;
    for (let i = 0; i <= L; i++) if (P[j * W + i] > m) m = P[j * W + i];
    if (m === 0) return false;
    for (let i = 0; i <= L; i++) P[j * W + i] /= m;
    cumLog += Math.log(m);
    LP[j] = cumLog;
  }
  if (P[k * W + L] === 0) return false;
  // backward DP, same rescaling
  cumLog = 0;
  for (let i = L; i >= 0; i--) Q[k * W + i] = i === L ? 1 : Q[k * W + i + 1] * wE[i];
  {
    let m = 0;
    for (let i = 0; i <= L; i++) if (Q[k * W + i] > m) m = Q[k * W + i];
    if (m === 0) return false;
    for (let i = 0; i <= L; i++) Q[k * W + i] /= m;
    cumLog += Math.log(m);
    LQ[k] = cumLog;
  }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    computeSpan(len);
    for (let i = L; i >= 0; i--) {
      let v = 0;
      if (i < L) v += Q[j * W + i + 1] * wE[i];
      const e = i + len;
      if (e <= L) {
        const rest = e === L ? Q[(j + 1) * W + L] : Q[(j + 1) * W + e + 1] * wE[e];
        v += spanF[i] * rest;
      }
      Q[j * W + i] = v;
    }
    let m = 0;
    for (let i = 0; i <= L; i++) if (Q[j * W + i] > m) m = Q[j * W + i];
    if (m === 0) return false;
    for (let i = 0; i <= L; i++) Q[j * W + i] /= m;
    cumLog += Math.log(m);
    LQ[j] = cumLog;
  }
  // combine in float space under a common scale M (cancels in the ratio)
  let M = -Infinity;
  for (let j = 0; j <= k; j++) {
    const s = LP[j] + LQ[j];
    if (s > M) M = s;
  }
  for (let j = 0; j < k; j++) {
    const s = LP[j] + LQ[j + 1];
    if (s > M) M = s;
  }
  for (let j = 0; j <= k; j++) scaleE[j] = Math.exp(LP[j] + LQ[j] - M);
  for (let j = 0; j < k; j++) scaleF[j] = Math.exp(LP[j] + LQ[j + 1] - M);
  for (let c = 0; c < L; c++) {
    let acc = 0;
    const we = wE[c];
    if (we !== 0) for (let j = 0; j <= k; j++) acc += P[j * W + c] * Q[j * W + c + 1] * scaleE[j];
    E[c] = acc * we;
  }
  F.fill(0, 0, L);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    computeSpan(len);
    const sf = scaleF[j];
    for (let s = 0; s + len <= L; s++) {
      const left = s === 0 ? (j === 0 ? 1 : 0) : P[j * W + s - 1] * wE[s - 1];
      if (left === 0) continue;
      const e = s + len;
      const right = e === L ? Q[(j + 1) * W + L] : Q[(j + 1) * W + e + 1] * wE[e];
      if (right === 0) continue;
      const pw = left * spanF[s] * right * sf;
      if (pw === 0) continue;
      for (let c = s; c < e; c++) F[c] += pw;
    }
  }
  for (let c = 0; c < L; c++) {
    if (F[c] === 0 && E[c] === 0) return false;
    logRatio[c] = F[c] === 0 ? -30 : E[c] === 0 ? 30 : Math.log(F[c]) - Math.log(E[c]);
  }
  return true;
}

// Run BP on a puzzle. fixed[] holds UNKNOWN/FILLED/EMPTY givens. rLO/cLO are
// warm-started in place. Returns {ok, belief, iters}; ok=false when some line
// is infeasible under the givens.
function runBP(puzzle, fixed, maxIter, damp, eps, rLO, cLO, sc) {
  const { width: W, height: H, rows, cols } = puzzle;
  const N = W * H;
  const { lo, fx, logRatio } = sc;
  const clamp = (v) => (v > BP_CLAMP ? BP_CLAMP : v < -BP_CLAMP ? -BP_CLAMP : v);
  let iters = 0;
  for (let iter = 0; iter < maxIter; iter++) {
    iters = iter + 1;
    let maxDelta = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        lo[x] = cLO[y * W + x];
        fx[x] = fixed[y * W + x];
      }
      if (!lineLogRatio(rows[y], lo.subarray(0, W), fx.subarray(0, W), sc)) return { ok: false, iters };
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        const nv = clamp((1 - damp) * rLO[i] + damp * (logRatio[x] - cLO[i]));
        const d = Math.abs(nv - rLO[i]);
        if (d > maxDelta) maxDelta = d;
        rLO[i] = nv;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        lo[y] = rLO[y * W + x];
        fx[y] = fixed[y * W + x];
      }
      if (!lineLogRatio(cols[x], lo.subarray(0, H), fx.subarray(0, H), sc)) return { ok: false, iters };
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        const nv = clamp((1 - damp) * cLO[i] + damp * (logRatio[y] - rLO[i]));
        const d = Math.abs(nv - cLO[i]);
        if (d > maxDelta) maxDelta = d;
        cLO[i] = nv;
      }
    }
    if (maxDelta < eps) break;
  }
  const belief = new Float64Array(N);
  for (let i = 0; i < N; i++) belief[i] = rLO[i] + cLO[i];
  return { ok: true, belief, iters };
}

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------

class Solver {
  constructor(puzzle, opts) {
    this.puzzle = puzzle;
    const { width: W, height: H, rows, cols } = puzzle;
    this.W = W;
    this.H = H;
    const maxL = Math.max(W, H);
    const maxK = Math.max(1, ...rows.map((r) => r.length), ...cols.map((c) => c.length));
    this.sc = makeScratch(maxL, maxK);
    this.lineBuf = new Int8Array(maxL);
    this.lineOut = new Int8Array(maxL);
    this.grid = new Int8Array(W * H);
    this.trail = [];
    // marginals (counting DP), refreshed lazily
    this.rowF = new Float64Array(W * H);
    this.rowE = new Float64Array(W * H);
    this.colF = new Float64Array(W * H);
    this.colE = new Float64Array(W * H);
    this.rowTot = new Float64Array(H).fill(Infinity);
    this.colTot = new Float64Array(W).fill(Infinity);
    this.margStaleRow = new Uint8Array(H).fill(1);
    this.margStaleCol = new Uint8Array(W).fill(1);
    // dirty flags for boolean propagation
    this.rowDirty = new Uint8Array(H);
    this.colDirty = new Uint8Array(W);
    this.nodes = 0;
    this.probes = 0;
    this.solution = null;
    this.rngState = 0;
    this.probeK = opts.probeK;
    this.probeBudget = opts.probeBudget;
    this.placementBranchMax = opts.placementBranchMax;
    this.boolCache = new Map();
    this.countCache = new Map();
    this.cacheCap = 20000;
  }

  rng() {
    let t = (this.rngState += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  setCell(i, v) {
    this.trail.push(i);
    this.grid[i] = v;
    const y = (i / this.W) | 0;
    const x = i % this.W;
    this.rowDirty[y] = 1;
    this.colDirty[x] = 1;
    this.margStaleRow[y] = 1;
    this.margStaleCol[x] = 1;
  }

  undo(mark) {
    const { W } = this;
    while (this.trail.length > mark) {
      const i = this.trail.pop();
      this.grid[i] = UNKNOWN;
      const y = (i / W) | 0;
      const x = i % W;
      this.rowDirty[y] = 1;
      this.colDirty[x] = 1;
      this.margStaleRow[y] = 1;
      this.margStaleCol[x] = 1;
    }
  }

  lineKey(isRow, idx, len) {
    let key = (isRow ? 'r' : 'c') + idx + ':';
    for (let i = 0; i < len; i++) key += this.lineBuf[i];
    return key;
  }

  // Boolean line solve with cache. Fills lineOut; returns false on contradiction.
  boolLine(isRow, idx) {
    const { W, H } = this;
    const { rows, cols } = this.puzzle;
    const len = isRow ? W : H;
    const key = this.lineKey(isRow, idx, len);
    let entry = this.boolCache.get(key);
    if (!entry) {
      const ok = solveLineBool(this.lineBuf.subarray(0, len), isRow ? rows[idx] : cols[idx], this.lineOut, this.sc);
      entry = ok ? { ok: true, out: this.lineOut.slice(0, len) } : { ok: false, out: null };
      if (this.boolCache.size >= this.cacheCap) this.boolCache.clear();
      this.boolCache.set(key, entry);
    }
    if (!entry.ok) return false;
    this.lineOut.set(entry.out);
    return true;
  }

  propagate() {
    const { W, H } = this;
    const lineBuf = this.lineBuf;
    const lineOut = this.lineOut;
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!this.rowDirty[y]) continue;
        this.rowDirty[y] = 0;
        for (let x = 0; x < W; x++) lineBuf[x] = this.grid[y * W + x];
        if (!this.boolLine(true, y)) return false;
        for (let x = 0; x < W; x++) {
          if (lineOut[x] !== lineBuf[x]) {
            this.setCell(y * W + x, lineOut[x]);
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!this.colDirty[x]) continue;
        this.colDirty[x] = 0;
        for (let y = 0; y < H; y++) lineBuf[y] = this.grid[y * W + x];
        if (!this.boolLine(false, x)) return false;
        for (let y = 0; y < H; y++) {
          if (lineOut[y] !== lineBuf[y]) {
            this.setCell(y * W + x, lineOut[y]);
            more = true;
          }
        }
      }
    }
    return true;
  }

  refreshMarginal(isRow, idx) {
    const { W, H } = this;
    const { rows, cols } = this.puzzle;
    const len = isRow ? W : H;
    const lineBuf = this.lineBuf;
    if (isRow) {
      const y = idx;
      for (let x = 0; x < W; x++) lineBuf[x] = this.grid[y * W + x];
    } else {
      const x = idx;
      for (let y = 0; y < H; y++) lineBuf[y] = this.grid[y * W + x];
    }
    const key = this.lineKey(isRow, idx, len);
    let entry = this.countCache.get(key);
    if (!entry) {
      const r = analyzeLine(lineBuf.subarray(0, len), isRow ? rows[idx] : cols[idx], this.sc);
      entry = r.ok
        ? { ok: true, total: r.total, f: this.sc.filledCount.slice(0, len), e: this.sc.emptyCount.slice(0, len) }
        : { ok: false, total: 0, f: null, e: null };
      if (this.countCache.size >= this.cacheCap) this.countCache.clear();
      this.countCache.set(key, entry);
    }
    if (!entry.ok) return false;
    if (isRow) {
      const y = idx;
      this.rowTot[y] = entry.total;
      for (let x = 0; x < W; x++) {
        this.rowF[y * W + x] = entry.f[x];
        this.rowE[y * W + x] = entry.e[x];
      }
      this.margStaleRow[y] = 0;
    } else {
      const x = idx;
      this.colTot[x] = entry.total;
      for (let y = 0; y < H; y++) {
        this.colF[y * W + x] = entry.f[y];
        this.colE[y * W + x] = entry.e[y];
      }
      this.margStaleCol[x] = 0;
    }
    return true;
  }

  refreshAllMarginals() {
    const { W, H } = this;
    for (let y = 0; y < H; y++) if (this.margStaleRow[y]) if (!this.refreshMarginal(true, y)) return false;
    for (let x = 0; x < W; x++) if (this.margStaleCol[x]) if (!this.refreshMarginal(false, x)) return false;
    return true;
  }

  isSolved() {
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) return false;
    return this.verify();
  }

  // Whether the (full) grid satisfies every clue.
  verify() {
    const { W, H } = this;
    const { rows, cols } = this.puzzle;
    const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    const clueOf = (cells) => {
      const out = [];
      let run = 0;
      for (const c of cells) {
        if (c === FILLED) run++;
        else if (run > 0) {
          out.push(run);
          run = 0;
        }
      }
      if (run > 0) out.push(run);
      return out;
    };
    for (let y = 0; y < H; y++) {
      if (!same(clueOf(this.grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
    }
    const col = new Array(H);
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) col[y] = this.grid[y * W + x];
      if (!same(clueOf(col), cols[x])) return false;
    }
    return true;
  }

  cellConf(i) {
    const rf = this.rowF[i];
    const re = this.rowE[i];
    const cf = this.colF[i];
    const ce = this.colE[i];
    const pr = rf / (rf + re);
    const pc = cf / (cf + ce);
    const o = (pr / (1 - pr)) * (pc / (1 - pc));
    const p = o / (1 + o);
    return { p, conf: Math.max(p, 1 - p) };
  }

  trial(cell, value) {
    const base = this.trail.length;
    this.setCell(cell, value);
    const ok = this.propagate();
    let assigns = null;
    let solved = false;
    let gridCopy = null;
    if (ok) {
      assigns = new Map();
      for (let t = base; t < this.trail.length; t++) {
        const i = this.trail[t];
        assigns.set(i, this.grid[i]);
      }
      solved = this.isSolved();
      if (solved) gridCopy = this.grid.slice();
    }
    this.undo(base);
    return { ok, solved, assigns, gridCopy };
  }

  // Probe up to K unknown cells (most confident first), applying exact deductions.
  probePass(K) {
    if (K <= 0 || this.probes >= this.probeBudget) return 'ok';
    if (!this.refreshAllMarginals()) return 'contradiction';
    const cand = [];
    for (let i = 0; i < this.grid.length; i++) {
      if (this.grid[i] !== UNKNOWN) continue;
      cand.push([this.cellConf(i).conf, i]);
    }
    cand.sort((a, b) => b[0] - a[0]);
    let probed = 0;
    for (const [, cell] of cand) {
      if (probed >= K || this.probes >= this.probeBudget) break;
      if (this.grid[cell] !== UNKNOWN) continue;
      probed++;
      this.probes++;
      const tF = this.trial(cell, FILLED);
      if (tF.solved) {
        this.solution = tF.gridCopy;
        return 'solved';
      }
      const tE = this.trial(cell, EMPTY);
      if (tE.solved) {
        this.solution = tE.gridCopy;
        return 'solved';
      }
      if (!tF.ok && !tE.ok) return 'contradiction';
      if (!tF.ok || !tE.ok) {
        const win = tF.ok ? tF : tE;
        for (const [i, v] of win.assigns) if (this.grid[i] === UNKNOWN) this.setCell(i, v);
        if (!this.propagate()) return 'contradiction';
      } else {
        let changed = false;
        for (const [i, v] of tF.assigns) {
          if (this.grid[i] === UNKNOWN && tE.assigns.get(i) === v) {
            this.setCell(i, v);
            changed = true;
          }
        }
        if (changed && !this.propagate()) return 'contradiction';
      }
      if (this.isSolved()) {
        this.solution = this.grid.slice();
        return 'solved';
      }
    }
    return 'ok';
  }

  // Returns {type:'cell', cell, first} or {type:'line', isRow, idx, placements} or null.
  chooseBranch(randomize) {
    const { W, H } = this;
    const { rows, cols } = this.puzzle;
    // line-placement branching when some line has few placements left
    let bestLine = -1;
    let bestTotal = Infinity;
    for (let y = 0; y < H; y++) {
      const t = this.rowTot[y];
      if (t > 1 && t < bestTotal) {
        bestTotal = t;
        bestLine = y;
      }
    }
    let bestIsRow = true;
    for (let x = 0; x < W; x++) {
      const t = this.colTot[x];
      if (t > 1 && t < bestTotal) {
        bestTotal = t;
        bestLine = x;
        bestIsRow = false;
      }
    }
    if (bestLine >= 0 && bestTotal <= this.placementBranchMax) {
      const len = bestIsRow ? W : H;
      if (bestIsRow) {
        for (let x = 0; x < W; x++) this.lineBuf[x] = this.grid[bestLine * W + x];
      } else {
        for (let y = 0; y < H; y++) this.lineBuf[y] = this.grid[y * W + bestLine];
      }
      const placements = enumeratePlacements(
        this.lineBuf.subarray(0, len),
        bestIsRow ? rows[bestLine] : cols[bestLine],
        this.placementBranchMax
      );
      if (placements.length > 1) {
        if (randomize) {
          // deterministic shuffle seeded by rng
          for (let i = placements.length - 1; i > 0; i--) {
            const j = Math.floor(this.rng() * (i + 1));
            const tmp = placements[i];
            placements[i] = placements[j];
            placements[j] = tmp;
          }
        }
        return { type: 'line', isRow: bestIsRow, idx: bestLine, placements };
      }
    }
    // cell branching on most confident cell
    let bestConf = -1;
    let bestI = -1;
    let bestV = FILLED;
    let secondConf = -1;
    let secondI = -1;
    let secondV = FILLED;
    for (let i = 0; i < this.grid.length; i++) {
      if (this.grid[i] !== UNKNOWN) continue;
      const { p, conf } = this.cellConf(i);
      const v = p >= 0.5 ? FILLED : EMPTY;
      if (conf > bestConf) {
        secondConf = bestConf;
        secondI = bestI;
        secondV = bestV;
        bestConf = conf;
        bestI = i;
        bestV = v;
      } else if (conf > secondConf) {
        secondConf = conf;
        secondI = i;
        secondV = v;
      }
    }
    if (bestI < 0) return null;
    let cell = bestI;
    let first = bestV;
    let conf = bestConf;
    if (randomize && secondI >= 0 && secondConf > bestConf - 0.02 && this.rng() < 0.3) {
      cell = secondI;
      first = secondV;
      conf = secondConf;
    }
    if (randomize && conf < 0.75 && this.rng() < 0.15) first = first === FILLED ? EMPTY : FILLED;
    return { type: 'cell', cell, first };
  }

  dfs(budget, randomize) {
    if (this.solution || this.nodes >= budget) return;
    this.nodes++;
    const mark = this.trail.length;
    if (!this.propagate()) {
      this.undo(mark);
      return;
    }
    if (this.isSolved()) {
      this.solution = this.grid.slice();
      return;
    }
    const pr = this.probePass(this.probeK);
    if (pr === 'solved') return;
    if (pr === 'contradiction') {
      this.undo(mark);
      return;
    }
    if (this.isSolved()) {
      this.solution = this.grid.slice();
      return;
    }
    if (!this.refreshAllMarginals()) {
      this.undo(mark);
      return;
    }
    const br = this.chooseBranch(randomize);
    if (!br) {
      this.undo(mark);
      return;
    }
    const mark2 = this.trail.length;
    if (br.type === 'cell') {
      for (const v of [br.first, br.first === FILLED ? EMPTY : FILLED]) {
        this.setCell(br.cell, v);
        this.dfs(budget, randomize);
        this.undo(mark2);
        if (this.solution || this.nodes >= budget) {
          this.undo(mark);
          return;
        }
      }
    } else {
      const { W } = this;
      for (const placement of br.placements) {
        if (br.isRow) {
          const y = br.idx;
          for (let x = 0; x < W; x++) {
            const i = y * W + x;
            if (this.grid[i] === UNKNOWN) this.setCell(i, placement[x]);
          }
        } else {
          const x = br.idx;
          for (let y = 0; y < this.H; y++) {
            const i = y * W + x;
            if (this.grid[i] === UNKNOWN) this.setCell(i, placement[y]);
          }
        }
        this.dfs(budget, randomize);
        this.undo(mark2);
        if (this.solution || this.nodes >= budget) {
          this.undo(mark);
          return;
        }
      }
    }
    this.undo(mark);
  }

  // Solve with restarts. Attempt budgets grow (Luby-like). Returns solution grid or null.
  solve(totalBudget, seedBase) {
    const luby = [1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8, 1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8, 16];
    const unit = Math.max(200, Math.floor(totalBudget / 10));
    let attempt = 0;
    while (!this.solution && this.nodes < totalBudget) {
      this.rngState = (seedBase + attempt * 2654435761) >>> 0;
      this.grid.fill(UNKNOWN);
      this.trail.length = 0;
      this.rowDirty.fill(1);
      this.colDirty.fill(1);
      this.margStaleRow.fill(1);
      this.margStaleCol.fill(1);
      const startNodes = this.nodes;
      const attemptBudget = Math.min(totalBudget, startNodes + unit * luby[attempt % luby.length]);
      this.dfs(attemptBudget, attempt > 0);
      attempt++;
      if (attempt > 200) break;
    }
    return this.solution;
  }

  // Reset the grid and set every given cell (givens: UNKNOWN/FILLED/EMPTY per cell).
  loadGivens(givens) {
    this.grid.fill(UNKNOWN);
    this.trail.length = 0;
    this.rowDirty.fill(1);
    this.colDirty.fill(1);
    this.margStaleRow.fill(1);
    this.margStaleCol.fill(1);
    for (let i = 0; i < givens.length; i++) if (givens[i] !== UNKNOWN) this.setCell(i, givens[i]);
  }

  // Propagate from givens only. Returns {ok, grid} — grid is the propagated
  // state (givens plus every cell line solving forces from them).
  propagateGivens(givens) {
    this.loadGivens(givens);
    const ok = this.propagate();
    return { ok, grid: ok ? this.grid.slice() : null };
  }

  // Depth-first finish from the current grid (givens already loaded and
  // propagated), branching on the unknown cell BP is most confident about,
  // majority value first. Single deterministic dive with backtracking.
  finishDFS(budget, beliefs) {
    if (this.solution || this.nodes >= budget) return;
    this.nodes++;
    const mark = this.trail.length;
    if (!this.propagate()) {
      this.undo(mark);
      return;
    }
    if (this.isSolved()) {
      this.solution = this.grid.slice();
      return;
    }
    // Branch cell (most confident unknown) and unknown count in one scan.
    // Probing is only worthwhile (and affordable) once few cells remain:
    // each probe costs two propagations.
    let cell = -1;
    let first = FILLED;
    let unknowns = 0;
    if (beliefs) {
      let best = -1;
      for (let i = 0; i < this.grid.length; i++) {
        if (this.grid[i] !== UNKNOWN) continue;
        unknowns++;
        const b = Math.abs(beliefs[i]);
        if (b > best) {
          best = b;
          cell = i;
          first = beliefs[i] >= 0 ? FILLED : EMPTY;
        }
      }
    } else {
      for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) unknowns++;
    }
    if (unknowns <= 300 && this.probeK > 0) {
      const pr = this.probePass(Math.min(this.probeK, 12));
      if (pr === 'solved') return;
      if (pr === 'contradiction') {
        this.undo(mark);
        return;
      }
      if (this.isSolved()) {
        this.solution = this.grid.slice();
        return;
      }
      if (cell >= 0 && this.grid[cell] !== UNKNOWN) cell = -1; // probing settled it
      if (cell < 0 && beliefs) {
        let best = -1;
        for (let i = 0; i < this.grid.length; i++) {
          if (this.grid[i] !== UNKNOWN) continue;
          const b = Math.abs(beliefs[i]);
          if (b > best) {
            best = b;
            cell = i;
            first = beliefs[i] >= 0 ? FILLED : EMPTY;
          }
        }
      }
    }
    if (cell < 0) {
      if (!this.refreshAllMarginals()) {
        this.undo(mark);
        return;
      }
      const br = this.chooseBranch(false);
      if (!br || br.type !== 'cell') {
        // fall back to the general DFS for line branching
        this.dfs(budget, false);
        return;
      }
      cell = br.cell;
      first = br.first;
    }
    const mark2 = this.trail.length;
    for (const v of [first, first === FILLED ? EMPTY : FILLED]) {
      this.setCell(cell, v);
      this.finishDFS(budget, beliefs);
      this.undo(mark2);
      if (this.solution || this.nodes >= budget) {
        this.undo(mark);
        return;
      }
    }
    this.undo(mark);
  }

  // Try to complete the puzzle from givens. Returns 'solved' | 'unsat' | 'budget'.
  tryFinish(givens, beliefs, nodeBudget) {
    this.solution = null;
    this.loadGivens(givens);
    if (!this.propagate()) return 'unsat';
    if (this.isSolved()) {
      this.solution = this.grid.slice();
      return 'solved';
    }
    this.finishDFS(nodeBudget, beliefs);
    if (this.solution) return 'solved';
    return this.nodes >= nodeBudget ? 'budget' : 'unsat';
  }

  // Best-effort partial grid: root propagation (+ probing) only. Deterministic.
  partialGrid() {
    this.grid.fill(UNKNOWN);
    this.trail.length = 0;
    this.rowDirty.fill(1);
    this.colDirty.fill(1);
    this.margStaleRow.fill(1);
    this.margStaleCol.fill(1);
    if (this.propagate()) {
      this.probePass(this.probeK * 4);
    }
    return this.grid.slice();
  }
}

// ---------------------------------------------------------------------------
// Puzzle I/O and driver
// ---------------------------------------------------------------------------

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function hashSeed(text) {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 16777619);
  return h >>> 0;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Deterministic budgets (nodes / probes / BP iterations), in phases: every
// puzzle first gets a modest exact budget; large unsolved puzzles then go
// through belief propagation + decimation + exact finish; anything still
// unsolved draws more exact search from a shared pool. Calibrated so the
// whole set finishes well inside the 60s wall budget on 1 CPU.
const PLACEMENT_BRANCH_MAX = 64;
const DEBUG = process.env.MAKEFUN_DEBUG === '1';

const phase1 = (cells) =>
  cells > 2500
    ? { nodes: 120, probes: 600, probeK: 16 }
    : cells > 1200
      ? { nodes: 1500, probes: 6000, probeK: 40 }
      : { nodes: 3000, probes: 12000, probeK: 60 };
const phase2Cap = (cells) =>
  cells > 2500
    ? { nodes: 2500, probes: 8000 }
    : cells > 1200
      ? { nodes: 6000, probes: 22000 }
      : { nodes: 3000, probes: 12000 };

// BP pipeline budgets (work units). BP runs in chunks; after each chunk a
// belief-guided DFS tries to finish. Easy puzzles converge in the first
// chunk; hard ones get more iterations, up to per-puzzle and global caps.
const BP_CHUNK_FIRST = 120;
const BP_CHUNK = 80;
const BP_ITERS_ROUND = 50;
const BP_ITERS_TOTAL = 480;
const BP_DAMP = 0.5;
const BP_EPS = 0.005;
const DECIMATE_MIN_BELIEF = 1.5;
const DECIMATE_BATCH0 = 1000;
const FINISH_NODES = 30000;
const FINISH_PROBES = 1500;
const FINISH_EARLY_UNKNOWNS = 300;
const GUIDED_NODES_PER_TRY = 5000;
const GUIDED_TRIES = 4;
const GUIDED_PROBES_PER_TRY = 1200;
// Global caps across all puzzles, so a set full of hard puzzles still
// finishes well inside the wall budget.
const GLOBAL_BP_ITERS = 900;
const GLOBAL_GUIDED_NODES = 36000;
const GLOBAL_PROBES = 10000;
const globalBudget = { bpIters: GLOBAL_BP_ITERS, guidedNodes: GLOBAL_GUIDED_NODES, probes: GLOBAL_PROBES };
// Per-puzzle caps, so one hard puzzle cannot starve the rest.
const PUZZLE_BP_ITERS = 440;
const PUZZLE_GUIDED_NODES = 16000;
const PUZZLE_PROBES = 5000;
const DECIMATE_MAX_CHECKS = 20;

// Belief propagation pipeline, stage A: root propagation, then BP in chunks
// with a belief-guided DFS after each chunk (from the root-forced givens
// only, so wrong beliefs cost a backtrack instead of poisoning a given set).
// State is kept on job.bp for stage B. Returns a solution grid or null.
function solveBPGuided(job) {
  const { puzzle, solver } = job;
  const N = puzzle.width * puzzle.height;
  const maxL = Math.max(puzzle.width, puzzle.height);
  const maxK = Math.max(1, ...puzzle.rows.map((r) => r.length), ...puzzle.cols.map((c) => c.length));
  const sc = makeBPScratch(maxL, maxK);
  const root = solver.propagateGivens(new Int8Array(N));
  if (!root.ok) return null;
  if (solver.isSolved()) return solver.grid.slice();
  const st = {
    sc,
    root,
    fixed: root.grid,
    rLO: new Float64Array(N),
    cLO: new Float64Array(N),
    beliefs: null,
    firstBeliefs: null,
    totalIters: 0,
    puzzleNodes: 0,
    probesAtStart: solver.probes,
  };
  job.bp = st;
  const probesLeft = () =>
    Math.min(PUZZLE_PROBES - (solver.probes - st.probesAtStart), globalBudget.probes);
  st.probesLeft = probesLeft;
  st.spendProbes = (before) => {
    globalBudget.probes -= solver.probes - before;
  };
  for (let attempt = 0; attempt < GUIDED_TRIES; attempt++) {
    const chunk = Math.min(
      attempt === 0 ? BP_CHUNK_FIRST : BP_CHUNK,
      globalBudget.bpIters,
      PUZZLE_BP_ITERS - st.totalIters
    );
    if (chunk <= 0) break;
    const bp = runBP(puzzle, st.fixed, chunk, BP_DAMP, BP_EPS, st.rLO, st.cLO, sc);
    globalBudget.bpIters -= bp.iters;
    st.totalIters += bp.iters;
    if (!bp.ok) return null;
    st.beliefs = bp.belief;
    if (!st.firstBeliefs) st.firstBeliefs = st.beliefs;
    const nodeCap = Math.min(
      GUIDED_NODES_PER_TRY,
      globalBudget.guidedNodes,
      PUZZLE_GUIDED_NODES - st.puzzleNodes
    );
    if (nodeCap <= 0) break;
    const savedProbeK = solver.probeK;
    solver.probeK = 12;
    solver.probeBudget = solver.probes + Math.min(GUIDED_PROBES_PER_TRY, Math.max(probesLeft(), 0));
    const before = solver.nodes;
    const probesBefore = solver.probes;
    const res = solver.tryFinish(root.grid, st.beliefs, before + nodeCap);
    globalBudget.guidedNodes -= solver.nodes - before;
    st.puzzleNodes += solver.nodes - before;
    st.spendProbes(probesBefore);
    solver.probeK = savedProbeK;
    if (res === 'solved') return solver.solution;
    if (res === 'unsat') break; // root givens are proven; cannot happen, but stop
  }
  return null;
}

// Stage B: decimation (fix confident cells in propagation-checked batches,
// BP re-run between batches) plus exact finishes from the decimated givens.
// Runs only for puzzles stage A could not solve, after every puzzle had its
// stage A turn, so one hard puzzle cannot starve the rest.
function solveBPDecimate(job) {
  const { puzzle, solver } = job;
  const st = job.bp;
  if (!st || !st.beliefs) return null;
  const N = puzzle.width * puzzle.height;
  const { sc, root, rLO, cLO } = st;
  let { fixed, beliefs, totalIters, puzzleNodes } = st;
  const firstBeliefs = st.firstBeliefs;
  const suspect = new Uint8Array(N);
  let batch = DECIMATE_BATCH0;
  const countUnknown = (g) => {
    let n = 0;
    for (let i = 0; i < N; i++) if (g[i] === UNKNOWN) n++;
    return n;
  };
  const tryFinishNow = (givens) => {
    solver.probeBudget = solver.probes + Math.min(FINISH_PROBES, Math.max(st.probesLeft(), 0));
    const cap = Math.min(
      FINISH_NODES,
      Math.max(globalBudget.guidedNodes, 0),
      Math.max(PUZZLE_GUIDED_NODES - puzzleNodes, 0)
    );
    const before = solver.nodes;
    const probesBefore = solver.probes;
    const res = solver.tryFinish(givens, beliefs, before + cap);
    globalBudget.guidedNodes -= solver.nodes - before;
    puzzleNodes += solver.nodes - before;
    st.spendProbes(probesBefore);
    return res;
  };
  let decimateChecks = 0;
  while (totalIters < Math.min(BP_ITERS_TOTAL, PUZZLE_BP_ITERS) && decimateChecks < DECIMATE_MAX_CHECKS) {
    const cand = [];
    for (let i = 0; i < N; i++) {
      if (fixed[i] === UNKNOWN && !suspect[i]) cand.push(i);
    }
    if (cand.length === 0) break;
    cand.sort((a, b) => Math.abs(beliefs[b]) - Math.abs(beliefs[a]) || a - b);
    if (Math.abs(beliefs[cand[0]]) < DECIMATE_MIN_BELIEF) break;
    const take = cand.slice(0, Math.min(batch, cand.length));
    const trial = Int8Array.from(fixed);
    for (const i of take) trial[i] = beliefs[i] >= 0 ? FILLED : EMPTY;
    decimateChecks++;
    const prop = solver.propagateGivens(trial);
    if (!prop.ok) {
      if (take.length === 1) {
        suspect[take[0]] = 1;
        batch = 500;
      } else {
        batch = Math.ceil(take.length / 2);
      }
      continue;
    }
    fixed = prop.grid;
    if (countUnknown(fixed) === 0) {
      return solver.verify() ? fixed.slice() : null;
    }
    batch = Math.min(DECIMATE_BATCH0, batch * 2);
    const roundIters = Math.min(BP_ITERS_ROUND, globalBudget.bpIters, PUZZLE_BP_ITERS - totalIters);
    if (roundIters <= 0) break;
    const bp = runBP(puzzle, fixed, roundIters, BP_DAMP, BP_EPS, rLO, cLO, sc);
    globalBudget.bpIters -= bp.iters;
    if (!bp.ok) break;
    beliefs = bp.belief;
    totalIters += bp.iters;
    if (countUnknown(fixed) <= FINISH_EARLY_UNKNOWNS) {
      const res = tryFinishNow(fixed);
      if (res === 'solved') return solver.solution;
      if (res === 'unsat') break;
    }
  }
  // final finish from the decimated givens
  let res = tryFinishNow(fixed);
  if (res === 'solved') return solver.solution;
  if (res === 'unsat') {
    // some givens are wrong: keep only the root-forced cells and the cells
    // the first BP run was most confident about, then finish again
    const fixed2 = Int8Array.from(root.grid);
    for (let i = 0; i < N; i++) {
      if (fixed2[i] === UNKNOWN && Math.abs(firstBeliefs[i]) >= 8) {
        fixed2[i] = firstBeliefs[i] >= 0 ? FILLED : EMPTY;
      }
    }
    const prop2 = solver.propagateGivens(fixed2);
    if (prop2.ok) {
      res = tryFinishNow(prop2.grid);
      if (res === 'solved') return solver.solution;
    }
  }
  return null;
}

const jobs = [];
for (const id of readdirSync(I).sort()) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const puzzle = readPuzzle(text);
  const cells = puzzle.width * puzzle.height;
  const b1 = phase1(cells);
  const solver = new Solver(puzzle, {
    probeK: b1.probeK,
    probeBudget: b1.probes,
    placementBranchMax: PLACEMENT_BRANCH_MAX,
  });
  jobs.push({ id, text, puzzle, cells, solver, solution: null });
}

// Write a job's current best answer (solution, else partial grid). Called
// after every phase so a wall-clock kill still leaves valid outputs behind.
const writeJob = (job) => {
  const grid = job.solution ?? job.solver.partialGrid();
  mkdirSync(join(O, job.id), { recursive: true });
  writeFileSync(join(O, job.id, 'solution.txt'), gridText(job.puzzle, grid));
};

// Phase 1
for (const job of jobs) {
  const b1 = phase1(job.cells);
  const t0 = DEBUG ? Date.now() : 0;
  job.solution = job.solver.solve(b1.nodes, hashSeed(job.text));
  if (DEBUG) {
    console.error(
      `${job.id} ${job.puzzle.width}x${job.puzzle.height} phase1: ${job.solution ? 'SOLVED' : 'partial'} nodes=${job.solver.nodes} probes=${job.solver.probes} ${Date.now() - t0}ms`
    );
  }
  if (job.solution) {
    job.solver.boolCache.clear();
    job.solver.countCache.clear();
  }
  writeJob(job);
}

// Phase BP stage A: belief-guided DFS for unsolved puzzles too large for
// the plain exact search to crack reliably.
for (const job of jobs) {
  if (job.solution || job.cells <= 1200) continue;
  const t0 = DEBUG ? Date.now() : 0;
  job.solution = solveBPGuided(job);
  if (DEBUG) {
    console.error(
      `${job.id} BP-guided: ${job.solution ? 'SOLVED' : 'partial'} nodes=${job.solver.nodes} probes=${job.solver.probes} ${Date.now() - t0}ms`
    );
  }
  job.solver.boolCache.clear();
  job.solver.countCache.clear();
  if (job.solution) writeJob(job);
}

// Phase BP stage B: decimation + exact finish for the still-unsolved.
for (const job of jobs) {
  if (job.solution || job.cells <= 1200) continue;
  const t0 = DEBUG ? Date.now() : 0;
  job.solution = solveBPDecimate(job);
  if (DEBUG) {
    console.error(
      `${job.id} BP-decimate: ${job.solution ? 'SOLVED' : 'partial'} nodes=${job.solver.nodes} probes=${job.solver.probes} ${Date.now() - t0}ms`
    );
  }
  job.solver.boolCache.clear();
  job.solver.countCache.clear();
  if (job.solution) writeJob(job);
}

// Phase 2: shared exact-search pool for unsolved small/mid puzzles, in id
// order. (Large puzzles that failed the BP pipeline are not retried here:
// plain exact search from the root is hopeless for them and only burns time.)
let poolNodes = 5000;
let poolProbes = 20000;
for (const job of jobs) {
  if (job.solution || poolNodes <= 0 || job.cells > 2500) continue;
  const cap = phase2Cap(job.cells);
  const addNodes = Math.min(cap.nodes, poolNodes);
  const addProbes = Math.min(cap.probes, poolProbes);
  if (addNodes <= 0) continue;
  const beforeNodes = job.solver.nodes;
  const beforeProbes = job.solver.probes;
  job.solver.probeBudget += addProbes;
  const t0 = DEBUG ? Date.now() : 0;
  job.solution = job.solver.solve(beforeNodes + addNodes, (hashSeed(job.text) ^ 0x9e3779b9) >>> 0);
  poolNodes -= job.solver.nodes - beforeNodes;
  poolProbes -= job.solver.probes - beforeProbes;
  job.solver.boolCache.clear();
  job.solver.countCache.clear();
  if (DEBUG) {
    console.error(
      `${job.id} phase2: ${job.solution ? 'SOLVED' : 'partial'} nodes=${job.solver.nodes} probes=${job.solver.probes} ${Date.now() - t0}ms`
    );
  }
  if (job.solution) writeJob(job);
}

for (const job of jobs) writeJob(job);
