// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Strategy (derived from the scoring function: 1,000 points per fully solved
// instance, 0 otherwise, 60 s wall for the whole set of 10):
//   1. Exact DP line solving to a fixed point (every line solved exactly, so all
//      forced cells are found; a completion count comes out of the same DP).
//   2. Targeted probing at every search node: the unknown cells of the most
//      constrained line are tried both ways; a value that contradicts is ruled
//      out, cells both trials agree on are learned.
//   3. Full probing at the root: every unknown cell tried both ways, passes
//      until a pass learns nothing. This collapses the 40-50-side puzzles
//      (thousands of unknowns down to a few dozen).
//   4. Depth-first search, branching on the cell whose trials settled the most
//      (probe-guided), filled first.
// Work is budgeted in counted line solves, never by the wall clock, so two runs
// produce byte-identical output. Budgets are sized by puzzle size, smallest
// first, under one global cap for the set.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0;
const F = 1;
const E = 2;

// ---------------------------------------------------------------------------
// Exact line solving. `line` holds U/F/E cells, `clue` its block lengths.
// Writes the forced values into `out` (every cell, so callers may reuse the
// buffer) and returns { ok, completions, changed }. `completions` counts the
// line's completions, capped at `cap`. Pure DP: forward/backward feasibility
// tables, then the cells every completion agrees on.
function solveLine(ctx, line, clue, out, cap) {
  const L = line.length;
  const k = clue.length;
  const preF = ctx.preF;
  const preE = ctx.preE;
  const fwd = ctx.fwd;
  const bwd = ctx.bwd;
  const canE = ctx.canE;
  const fillMark = ctx.fillMark;
  const ways = ctx.ways;
  for (let i = 0; i < L; i++) {
    preF[i + 1] = preF[i] + (line[i] === F ? 1 : 0);
    preE[i + 1] = preE[i] + (line[i] === E ? 1 : 0);
  }
  const noF = (a, b) => preF[b] - preF[a] === 0;
  const noE = (a, b) => preE[b] - preE[a] === 0;
  const W1 = L + 1;
  // The DP reads boundary cells (fwd[j*W1], bwd[j*W2+L], ways[j*W1]) that its
  // own loops never write; with reused scratch they would hold stale values
  // from a call with a different stride, so zero the used regions first.
  fwd.fill(0, 0, (k + 1) * W1);
  bwd.fill(0, 0, (k + 1) * (L + 2));
  ways.fill(0, 0, (k + 1) * W1);
  canE.fill(0, 0, L);
  fillMark.fill(0, 0, L + 1);
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (line[i - 1] !== F && fwd[base + i - 1]) ok = 1;
      const s = i - len;
      if (!ok && s >= 0 && noE(s, i)) {
        if (j === 1) ok = fwd[s] ? 1 : 0;
        else if (s >= 1 && line[s - 1] !== F && fwd[prev + s - 1]) ok = 1;
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * W1 + L]) return { ok: false, completions: 0, changed: 0 };
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== F && bwd[base + i + 1]) ok = 1;
      const e = i + len;
      if (!ok && e <= L && noE(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] ? 1 : 0;
        else if (e < L && line[e] !== F && bwd[next + e + 1]) ok = 1;
      }
      bwd[base + i] = ok;
    }
  }
  for (let c = 0; c < L; c++) {
    if (line[c] === F) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] && bwd[j * W2 + c + 1]) {
        canE[c] = 1;
        break;
      }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const left = j === 0 ? !!fwd[s] : s >= 1 && line[s - 1] !== F && !!fwd[j * W1 + s - 1];
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? !!bwd[k * W2 + e] : e < L && line[e] !== F && !!bwd[(j + 1) * W2 + e + 1];
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  let changed = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const canF = run > 0;
    const ce = canE[c] === 1;
    if (line[c] === F) {
      out[c] = F;
      if (!canF) return { ok: false, completions: 0, changed: 0 };
      continue;
    }
    if (!canF && !ce) return { ok: false, completions: 0, changed: 0 };
    if (line[c] === U) {
      if (canF && !ce) {
        out[c] = F;
        changed++;
      } else if (ce && !canF) {
        out[c] = E;
        changed++;
      } else {
        out[c] = U;
      }
    } else {
      out[c] = line[c];
    }
  }
  for (let i = 0; i <= L; i++) ways[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== F) v += ways[base + i - 1];
      const s = i - len;
      if (s >= 0 && noE(s, i)) {
        if (j === 1) {
          if (fwd[s]) v += 1;
        } else if (s >= 1 && line[s - 1] !== F) {
          v += ways[prev + s - 1];
        }
      }
      ways[base + i] = v > cap ? cap : v;
    }
  }
  return { ok: true, completions: Math.min(cap, ways[k * W1 + L]), changed };
}

// Whether a full grid satisfies every clue.
function verifyGrid(puz, grid) {
  const W = puz.W;
  const H = puz.H;
  const rows = puz.rows;
  const cols = puz.cols;
  for (let y = 0; y < H; y++) {
    let runLen = 0;
    let bi = 0;
    for (let x = 0; x <= W; x++) {
      const f = x < W && grid[y * W + x] === F;
      if (f) {
        runLen++;
      } else if (runLen > 0) {
        if (rows[y][bi++] !== runLen) return false;
        runLen = 0;
      }
    }
    if (bi !== rows[y].length) return false;
  }
  for (let x = 0; x < W; x++) {
    let runLen = 0;
    let bi = 0;
    for (let y = 0; y <= H; y++) {
      const f = y < H && grid[y * W + x] === F;
      if (f) {
        runLen++;
      } else if (runLen > 0) {
        if (cols[x][bi++] !== runLen) return false;
        runLen = 0;
      }
    }
    if (bi !== cols[x].length) return false;
  }
  return true;
}

// Per-search scratch buffers, sized for the puzzle at hand.
function makeCtx(W, H, maxK) {
  const Lmax = Math.max(W, H);
  return {
    preF: new Int32Array(Lmax + 1),
    preE: new Int32Array(Lmax + 1),
    fwd: new Uint8Array((maxK + 1) * (Lmax + 1)),
    bwd: new Uint8Array((maxK + 1) * (Lmax + 2)),
    canE: new Uint8Array(Lmax),
    fillMark: new Int32Array(Lmax + 1),
    ways: new Int32Array((maxK + 1) * (Lmax + 1)),
    rowBuf: new Int8Array(W),
    rowOut: new Int8Array(W),
    colBuf: new Int8Array(H),
    colOut: new Int8Array(H),
    rowDirty: new Uint8Array(H),
    colDirty: new Uint8Array(W),
    trialA: new Int8Array(W * H),
    trialB: new Int8Array(W * H),
  };
}

// Line solving to a fixed point on `grid` (changed in place). seedDr/seedDc
// optionally seed the dirty sets (a trial starts from one changed cell only).
// Returns 'solved' | 'stuck' | 'contra' | 'budget'.
function propagate(ctx, puz, grid, stats, seedDr, seedDc) {
  const W = puz.W;
  const H = puz.H;
  const rows = puz.rows;
  const cols = puz.cols;
  const rowDirty = ctx.rowDirty;
  const colDirty = ctx.colDirty;
  rowDirty.fill(0);
  colDirty.fill(0);
  if (seedDr) rowDirty.set(seedDr);
  else rowDirty.fill(1);
  if (seedDc) colDirty.set(seedDc);
  else colDirty.fill(1);
  const rowBuf = ctx.rowBuf;
  const rowOut = ctx.rowOut;
  const colBuf = ctx.colBuf;
  const colOut = ctx.colOut;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === U) unk++;
      }
      if (!unk) continue;
      stats.work++;
      if (stats.work > stats.budget) return 'budget';
      const r = solveLine(ctx, rowBuf, rows[y], rowOut, 4096);
      if (!r.ok) return 'contra';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x] && rowOut[x] !== U) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === U) unk++;
      }
      if (!unk) continue;
      stats.work++;
      if (stats.work > stats.budget) return 'budget';
      const r = solveLine(ctx, colBuf, cols[x], colOut, 4096);
      if (!r.ok) return 'contra';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y] && colOut[y] !== U) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === U) return 'stuck';
  return verifyGrid(puz, grid) ? 'solved' : 'contra';
}

// One trial: set `cell` to `value` in scratch grid `out`, propagate from its
// row and column only. Returns { status, settled }: settled counts the cells
// the trial newly decided.
function trial(ctx, puz, base, cell, value, stats, out) {
  const W = puz.W;
  const H = puz.H;
  out.set(base);
  out[cell] = value;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const st = propagate(ctx, puz, out, stats, dr, dc);
  let settled = 0;
  for (let i = 0; i < out.length; i++) {
    if (base[i] === U && out[i] !== U) settled++;
  }
  return { status: st, settled };
}

// The unknown cells of the line (row or column) with the fewest unknowns.
function constrainedCells(puz, grid) {
  const W = puz.W;
  const H = puz.H;
  let best = null;
  let bestN = Infinity;
  for (let y = 0; y < H; y++) {
    const cells = [];
    for (let x = 0; x < W; x++) if (grid[y * W + x] === U) cells.push(y * W + x);
    if (cells.length > 0 && cells.length < bestN) {
      bestN = cells.length;
      best = cells;
      if (bestN <= 1) break;
    }
  }
  if (bestN > 1) {
    for (let x = 0; x < W; x++) {
      const cells = [];
      for (let y = 0; y < H; y++) if (grid[y * W + x] === U) cells.push(y * W + x);
      if (cells.length > 0 && cells.length < bestN) {
        bestN = cells.length;
        best = cells;
        if (bestN <= 1) break;
      }
    }
  }
  return best !== null ? best : [];
}

// Targeted probing on `grid` (in place): the unknown cells of the most
// constrained line, tried both ways. A value that contradicts is ruled out;
// cells both trials agree on are learned. Returns { status, branch }, where
// `branch` is the trialed cell whose worse trial settled the most (the best
// cell to branch on), or null.
function probe(ctx, puz, grid, stats, maxCells) {
  let st = propagate(ctx, puz, grid, stats);
  if (st !== 'stuck') return { status: st, branch: null };
  let bestCell = -1;
  let bestScore = -1;
  for (;;) {
    const cells = constrainedCells(puz, grid);
    if (cells.length === 0) return { status: 'stuck', branch: null };
    let progress = false;
    for (const cell of cells.slice(0, maxCells)) {
      if (grid[cell] !== U) continue;
      const a = trial(ctx, puz, grid, cell, F, stats, ctx.trialA);
      if (stats.work > stats.budget) return { status: 'budget', branch: null };
      if (a.status === 'solved') {
        grid.set(ctx.trialA);
        return { status: 'solved', branch: null };
      }
      const b = trial(ctx, puz, grid, cell, E, stats, ctx.trialB);
      if (stats.work > stats.budget) return { status: 'budget', branch: null };
      if (b.status === 'solved' && a.status === 'contra') {
        grid.set(ctx.trialB);
        return { status: 'solved', branch: null };
      }
      if (a.status === 'contra' && b.status === 'contra') return { status: 'contra', branch: null };
      if (a.status === 'contra') {
        grid[cell] = E;
        st = propagate(ctx, puz, grid, stats);
        if (st !== 'stuck') return { status: st, branch: null };
        progress = true;
        break;
      }
      if (b.status === 'contra') {
        grid[cell] = F;
        st = propagate(ctx, puz, grid, stats);
        if (st !== 'stuck') return { status: st, branch: null };
        progress = true;
        break;
      }
      const score = Math.min(a.settled, b.settled);
      if (score > bestScore) {
        bestScore = score;
        bestCell = cell;
      }
      let common = 0;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === U && ctx.trialA[i] !== U && ctx.trialA[i] === ctx.trialB[i]) {
          grid[i] = ctx.trialA[i];
          common++;
        }
      }
      if (common > 0) {
        st = propagate(ctx, puz, grid, stats);
        if (st !== 'stuck') return { status: st, branch: null };
        progress = true;
        break;
      }
    }
    if (!progress) return { status: 'stuck', branch: bestCell >= 0 ? bestCell : null };
  }
}

// Full probing at the root: every unknown cell tried both ways, passes until
// a pass learns nothing. Returns 'solved' | 'stuck' | 'contra' | 'budget'.
function fullProbe(ctx, puz, grid, stats, maxPasses) {
  let st = propagate(ctx, puz, grid, stats);
  if (st !== 'stuck') return st;
  for (let pass = 0; pass < maxPasses; pass++) {
    let learned = false;
    const cells = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === U) cells.push(i);
    for (const cell of cells) {
      if (grid[cell] !== U) continue;
      if (stats.work > stats.budget) return 'budget';
      const a = trial(ctx, puz, grid, cell, F, stats, ctx.trialA);
      if (a.status === 'solved') {
        grid.set(ctx.trialA);
        return 'solved';
      }
      const b = trial(ctx, puz, grid, cell, E, stats, ctx.trialB);
      if (b.status === 'solved' && a.status === 'contra') {
        grid.set(ctx.trialB);
        return 'solved';
      }
      if (a.status === 'contra' && b.status === 'contra') return 'contra';
      if (a.status === 'contra') {
        grid[cell] = E;
        learned = true;
        st = propagate(ctx, puz, grid, stats);
        if (st !== 'stuck') return st;
      } else if (b.status === 'contra') {
        grid[cell] = F;
        learned = true;
        st = propagate(ctx, puz, grid, stats);
        if (st !== 'stuck') return st;
      } else {
        let common = 0;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === U && ctx.trialA[i] !== U && ctx.trialA[i] === ctx.trialB[i]) {
            grid[i] = ctx.trialA[i];
            common++;
          }
        }
        if (common > 0) {
          learned = true;
          st = propagate(ctx, puz, grid, stats);
          if (st !== 'stuck') return st;
        }
      }
    }
    if (!learned) return 'stuck';
  }
  return 'stuck';
}

// Solve one puzzle within `budget` counted line solves. opts: maxCells
// (targeted probe width), fullRoot (run full probing at the root),
// fullRootBudget (work cap for it).
function search(puz, budget, opts) {
  const maxCells = opts.maxCells;
  const fullRoot = opts.fullRoot;
  const fullRootBudget = opts.fullRootBudget;
  const stats = { work: 0, budget, nodes: 0 };
  const W = puz.W;
  const H = puz.H;
  let maxK = 0;
  for (const c of puz.rows) if (c.length > maxK) maxK = c.length;
  for (const c of puz.cols) if (c.length > maxK) maxK = c.length;
  const ctx = makeCtx(W, H, maxK);
  let solution = null;
  const rootGrid = new Int8Array(W * H);

  if (fullRoot) {
    const saved = stats.budget;
    stats.budget = Math.min(budget, stats.work + fullRootBudget);
    const st = fullProbe(ctx, puz, rootGrid, stats, 20);
    stats.budget = saved;
    if (st === 'solved') return { solution: rootGrid, best: rootGrid, work: stats.work, solved: true };
    if (st === 'contra') return { solution: null, best: rootGrid, work: stats.work, solved: false };
  }

  function dfs(grid, depth) {
    if (solution !== null || stats.work > stats.budget) return false;
    stats.nodes++;
    const pr = probe(ctx, puz, grid, stats, maxCells);
    const st = pr.status;
    if (st === 'contra' || st === 'budget') return false;
    if (st === 'solved') {
      solution = grid;
      return true;
    }
    let cell = -1;
    if (pr.branch !== null && grid[pr.branch] === U) cell = pr.branch;
    if (cell < 0) {
      const cells = constrainedCells(puz, grid);
      if (cells.length === 0) return false;
      cell = cells[0];
    }
    for (const v of [F, E]) {
      const g = grid.slice();
      g[cell] = v;
      if (dfs(g, depth + 1)) return true;
      if (stats.work > stats.budget) return false;
    }
    return false;
  }
  dfs(rootGrid, 0);
  return { solution, best: rootGrid, work: stats.work, solved: solution !== null };
}

// ---------------------------------------------------------------------------
// Entry point: read every instance under the input dir, solve smallest first
// under one global work cap, write every answer (best effort when unsolved,
// so the format gate always passes).
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const parts = lines[0].trim().split(/\s+/);
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    W: width,
    H: height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

function gridText(grid, W, H) {
  const rows = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === F ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

// Work budget for one puzzle, by its larger side. The full root probe gets
// its own smaller cap inside it.
function puzzleBudget(puz) {
  const S = Math.max(puz.W, puz.H);
  if (S <= 30) return { budget: 20000, fullRootBudget: 20000 };
  if (S <= 55) return { budget: 300000, fullRootBudget: 250000 };
  return { budget: 25000, fullRootBudget: 25000 };
}

const INPUT = process.env.MAKEFUN_INPUT_DIR !== undefined ? process.env.MAKEFUN_INPUT_DIR : '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR !== undefined ? process.env.MAKEFUN_OUTPUT_DIR : '/output';
const GLOBAL_BUDGET = 500000;

const ids = readdirSync(INPUT)
  .filter((id) => {
    try {
      readFileSync(join(INPUT, id, 'puzzle.txt'));
      return true;
    } catch {
      return false;
    }
  })
  .sort();
const jobs = ids.map((id) => ({ id, puz: readPuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8')) }));
jobs.sort((a, b) => Math.max(a.puz.W, a.puz.H) - Math.max(b.puz.W, b.puz.H) || (a.id < b.id ? -1 : 1));

let remaining = GLOBAL_BUDGET;
for (const job of jobs) {
  const caps = puzzleBudget(job.puz);
  const budget = Math.min(caps.budget, remaining);
  const r = search(job.puz, budget, {
    maxCells: 16,
    fullRoot: true,
    fullRootBudget: caps.fullRootBudget,
  });
  remaining -= r.work;
  if (remaining < 0) remaining = 0;
  const grid = r.solution !== null ? r.solution : r.best;
  mkdirSync(join(OUTPUT, job.id), { recursive: true });
  writeFileSync(join(OUTPUT, job.id, 'solution.txt'), gridText(grid, job.puz.W, job.puz.H));
}
