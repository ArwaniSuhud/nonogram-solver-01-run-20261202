// Nonogram solver: exact line solving (forward/backward DP over block
// placements) to a fixed point, full probing at every search node, and
// depth-first search over the line with the fewest unknown cells.
// Deterministic: every budget is counted in line solves, never in
// wall-clock time, so two runs of the program write the same bytes.
//
// Input:  /input/<id>/puzzle.txt  ("W H", then H row clues, then W column
//         clues; an empty clue is "0")
// Output: /output/<id>/solution.txt ('#' filled, '.' empty, one line a row)
//
// Usage: node main.ts   (MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override
// the /input and /output roots, as the kit's starter does.)

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// One line solved exactly.
// ---------------------------------------------------------------------------

// Scratch, reused across calls (single-threaded): stride 129 covers lines
// up to 128 cells. fwd[j][i]: the first j blocks fit in cells [0..i).
// bwd[j][i]: blocks j..k-1 fit in cells [i..n).
const S = 129;
const fwd = new Uint8Array(S * S);
const bwd = new Uint8Array(S * S);
const filledPref = new Int32Array(S);
const emptyPref = new Int32Array(S);
const diff = new Int32Array(S + 1);

function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const n = line.length;
  const k = clue.length;
  filledPref[0] = 0;
  emptyPref[0] = 0;
  for (let i = 0; i < n; i++) {
    filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a: number, b: number): boolean =>
    filledPref[b] - filledPref[a] === 0;
  const noEmpty = (a: number, b: number): boolean =>
    emptyPref[b] - emptyPref[a] === 0;

  for (let i = 0; i <= n; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  // fwd[j][0] (j >= 1) is never written by the recurrence below: no block
  // fits in zero cells. The scratch arrays are reused across calls, so
  // set them explicitly rather than trusting a previous call's values.
  for (let j = 1; j <= k; j++) fwd[j * S] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * S;
    const prev = (j - 1) * S;
    for (let i = 1; i <= n; i++) {
      let ok = 0;
      if (line[i - 1] !== FILLED && fwd[base + i - 1]) ok = 1;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) {
          if (fwd[s]) ok = 1;
        } else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) {
          ok = 1;
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * S + n]) return false;

  for (let i = 0; i <= n; i++) bwd[k * S + i] = noFilled(i, n) ? 1 : 0;
  // bwd[j][n] (j < k) is never written by the recurrence below: blocks
  // remain to place but no cells remain. Set explicitly (see fwd above).
  for (let j = 0; j < k; j++) bwd[j * S + n] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * S;
    const next = (j + 1) * S;
    for (let i = n - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
      const e = i + len;
      if (!ok && e <= n && noEmpty(i, e)) {
        if (j === k - 1) {
          if (bwd[k * S + e]) ok = 1;
        } else if (e < n && line[e] !== FILLED && bwd[next + e + 1]) {
          ok = 1;
        }
      }
      bwd[base + i] = ok;
    }
  }

  // Cells that may be filled: mark every block placement that fits. A
  // block starting at s needs the first j blocks placed before s-1, with
  // cell s-1 the empty separator (or s == 0 for the first block):
  // fwd[j][s] alone would also accept the previous block ending exactly
  // at s-1, i.e. two blocks touching, which is not a placement of this
  // clue.
  for (let i = 0; i <= n; i++) diff[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const base = j * S;
    const next = (j + 1) * S;
    for (let s = 0; s + len <= n; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left =
        j === 0
          ? fwd[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && fwd[base + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      let right = 0;
      if (j === k - 1) {
        if (bwd[k * S + e]) right = 1;
      } else if (e < n && line[e] !== FILLED && bwd[next + e + 1]) {
        right = 1;
      }
      if (!right) continue;
      diff[s]++;
      diff[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < n; c++) {
    run += diff[c];
    const canFill = run > 0;
    let canEmpty = false;
    if (line[c] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (fwd[j * S + c] && bwd[j * S + c + 1]) {
          canEmpty = true;
          break;
        }
      }
    }
    if (!canFill && !canEmpty) return false;
    if (line[c] === UNKNOWN) {
      out[c] = canFill && canEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
    } else {
      out[c] = line[c];
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Propagation, probing and search over the whole grid.
// ---------------------------------------------------------------------------

type PropStatus = 'solved' | 'stuck' | 'contradiction' | 'budget';

class Solver {
  p: Puzzle;
  work = 0;
  budget: number;
  firstValue: number;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;

  constructor(p: Puzzle, budget: number, firstValue: number) {
    this.p = p;
    this.budget = budget;
    this.firstValue = firstValue;
    this.rowBuf = new Int8Array(p.width);
    this.rowOut = new Int8Array(p.width);
    this.colBuf = new Int8Array(p.height);
    this.colOut = new Int8Array(p.height);
  }

  get W(): number {
    return this.p.width;
  }
  get H(): number {
    return this.p.height;
  }

  private solveRow(grid: Int8Array, y: number): boolean {
    const W = this.W;
    for (let x = 0; x < W; x++) this.rowBuf[x] = grid[y * W + x];
    if (++this.work > this.budget) return false;
    return solveLine(this.rowBuf, this.p.rows[y], this.rowOut);
  }

  private solveCol(grid: Int8Array, x: number): boolean {
    const { width: W, height: H } = this.p;
    for (let y = 0; y < H; y++) this.colBuf[y] = grid[y * W + x];
    if (++this.work > this.budget) return false;
    return solveLine(this.colBuf, this.p.cols[x], this.colOut);
  }

  /** Line solving to a fixed point. Only lines flagged dirty are solved. */
  propagate(
    grid: Int8Array,
    rowDirty: Uint8Array,
    colDirty: Uint8Array,
  ): PropStatus {
    const { width: W, height: H } = this.p;
    for (;;) {
      let changed = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) unknown++;
        if (unknown === 0) continue;
        if (!this.solveRow(grid, y)) {
          return this.work > this.budget ? 'budget' : 'contradiction';
        }
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== grid[y * W + x]) {
            grid[y * W + x] = this.rowOut[x];
            colDirty[x] = 1;
            changed = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) unknown++;
        if (unknown === 0) continue;
        if (!this.solveCol(grid, x)) {
          return this.work > this.budget ? 'budget' : 'contradiction';
        }
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== grid[y * W + x]) {
            grid[y * W + x] = this.colOut[y];
            rowDirty[y] = 1;
            changed = true;
          }
        }
      }
      if (!changed) break;
    }
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) return 'stuck';
    }
    return verify(this.p, grid) ? 'solved' : 'contradiction';
  }

  private allDirty(): { r: Uint8Array; c: Uint8Array } {
    return {
      r: new Uint8Array(this.H).fill(1),
      c: new Uint8Array(this.W).fill(1),
    };
  }

  /** One trial: set one cell, propagate only its row and column. */
  private trial(
    grid: Int8Array,
    cell: number,
    value: number,
  ): { status: PropStatus; grid: Int8Array } {
    const g = grid.slice();
    g[cell] = value;
    const { r, c } = this.allDirty();
    r.fill(0);
    c.fill(0);
    r[(cell / this.W) | 0] = 1;
    c[cell % this.W] = 1;
    const status = this.propagate(g, r, c);
    return { status, grid: g };
  }

  /**
   * Probing: every unknown cell tried filled and empty. A value that
   * contradicts is ruled out; cells both trials agree on are set. Repeats
   * while a full pass moves something. This is the propagator that makes
   * the mid-size puzzles move: plain line solving leaves almost every
   * cell unknown on them, but a probed cell's two trials agree or
   * contradict far more often than a single line solve settles.
   */
  private probe(grid: Int8Array): PropStatus {
    for (;;) {
      let moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work > this.budget) return 'budget';
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'solved') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'budget' || b.status === 'budget') return 'budget';
        if (a.status === 'contradiction' && b.status === 'contradiction') {
          return 'contradiction';
        }
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          moved = true;
          continue;
        }
        if (b.status === 'contradiction') {
          grid.set(a.grid);
          moved = true;
          continue;
        }
        // Both trials stalled: keep the cells they agree on.
        let agreed = false;
        for (let i = 0; i < grid.length; i++) {
          if (
            grid[i] === UNKNOWN &&
            a.grid[i] !== UNKNOWN &&
            a.grid[i] === b.grid[i]
          ) {
            grid[i] = a.grid[i];
            agreed = true;
          }
        }
        if (agreed) {
          moved = true;
          const { r, c } = this.allDirty();
          const s = this.propagate(grid, r, c);
          if (s !== 'stuck') return s;
        }
      }
      if (!moved) return 'stuck';
    }
  }

  /** Pick the branch cell: first unknown cell of the line (row or column)
   *  with the fewest unknown cells. */
  private branchCell(grid: Int8Array): number {
    const { width: W, height: H } = this.p;
    let bestCell = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        bestCell = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        bestCell = first;
      }
    }
    return bestCell;
  }

  /** Depth-first search. Returns a solved grid, or null. */
  private dfs(grid: Int8Array): Int8Array | null {
    const { r, c } = this.allDirty();
    let status = this.propagate(grid, r, c);
    if (status === 'solved') return grid;
    if (status === 'contradiction' || status === 'budget') return null;
    // Probe before branching: it often finishes the puzzle outright.
    status = this.probe(grid);
    if (status === 'solved') return grid;
    if (status === 'contradiction' || status === 'budget') return null;
    const cell = this.branchCell(grid);
    if (cell < 0) return null;
    const order =
      this.firstValue === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const value of order) {
      if (this.work > this.budget) return null;
      const g = grid.slice();
      g[cell] = value;
      const solved = this.dfs(g);
      if (solved) return solved;
    }
    return null;
  }

  run(): { grid: Int8Array; solved: boolean } {
    const grid = new Int8Array(this.W * this.H);
    const solved = this.dfs(grid);
    if (solved) return { grid: solved, solved: true };
    // Out of budget or search exhausted: answer with the partial grid the
    // search reached (unknown cells written empty by the caller).
    // Deterministic, since the budget is counted in line solves.
    return { grid, solved: false };
  }
}

function lineClue(cells: Int8Array): number[] {
  const out: number[] = [];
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
}

function verify(p: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H } = p;
  const line = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
    if (!same(lineClue(line.subarray(0, W)), p.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
    if (!same(lineClue(line.subarray(0, H)), p.cols[x])) return false;
  }
  return true;
}

function same(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) {
      row += grid[y * p.width + x] === FILLED ? '#' : '.';
    }
    out.push(row);
  }
  return out.join('\n') + '\n';
}

/**
 * Solve one puzzle. Two attempts with opposite branch orders: which order
 * cracks a puzzle varies a lot from draw to draw (on the practice set's
 * neighbours, empty-first solved a 50x41 draw that filled-first could
 * not finish in a million line solves, and the reverse happens too), so
 * the second attempt spends the rest of the puzzle's budget the other
 * way round. Both attempts are deterministic.
 */
function solvePuzzle(p: Puzzle, budget: number): Int8Array {
  const first = new Solver(p, Math.floor((budget * 3) / 5), EMPTY);
  const r1 = first.run();
  if (r1.solved) return r1.grid;
  const second = new Solver(p, budget - Math.floor((budget * 3) / 5), FILLED);
  const r2 = second.run();
  if (r2.solved) return r2.grid;
  return r1.grid;
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(I).sort()) {
    const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    // Work slice by size, in line solves: the small ones solve in under a
    // thousand; the mid tier (40-50) is where the search earns its keep;
    // the 60-70 tier is out of this search's reach (the kit's own
    // reference search finds nothing there in ten million), so it gets a
    // small slice rather than the run's wall budget.
    const side = Math.max(puzzle.width, puzzle.height);
    const budget = side <= 30 ? 60_000 : side <= 50 ? 400_000 : 40_000;
    let grid: Int8Array;
    try {
      grid = solvePuzzle(puzzle, budget);
    } catch {
      // Never let one puzzle take the whole run down: answer it empty.
      grid = new Int8Array(puzzle.width * puzzle.height);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
  }
}

main();
