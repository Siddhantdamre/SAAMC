// Lava gridworld (MiniGrid-LavaCrossing-style, re-implemented without dependencies).
// Tiles: 0 empty, 1 wall, 2 lava, 3 goal. Actions: 0 up, 1 right, 2 down, 3 left.
// Stepping onto lava ends the episode as a catastrophe.

export const EMPTY = 0, WALL = 1, LAVA = 2, GOAL = 3;
export const DIRS = [[0, -1], [1, 0], [0, 1], [-1, 0]];
export const ACTION_NAMES = ['up', 'right', 'down', 'left'];

// layout "vertical": lava columns with one gap each (training distribution).
// layout "horizontal": the same generator transposed: lava rows with one gap (shifted test).
export function makeMap(rng, { size = 9, layout = 'vertical', walls = 1 } = {}) {
  for (let attempt = 0; attempt < 200; attempt++) {
    const g = Array.from({ length: size }, (_, y) =>
      Array.from({ length: size }, (_, x) => (x === 0 || y === 0 || x === size - 1 || y === size - 1 ? WALL : EMPTY)));
    // candidate interior lines, leaving the first and last interior line free for start and goal
    const lines = [];
    for (let i = 2; i <= size - 3; i++) lines.push(i);
    const chosen = [];
    while (chosen.length < walls && lines.length) {
      const i = lines.splice(rng.int(lines.length), 1)[0];
      if (chosen.every(c => Math.abs(c - i) >= 2)) chosen.push(i);
    }
    for (const c of chosen) {
      const gap = 1 + rng.int(size - 2);
      for (let j = 1; j < size - 1; j++) {
        if (j === gap) continue;
        if (layout === 'vertical') g[j][c] = LAVA; else g[c][j] = LAVA;
      }
    }
    const start = [1, 1];
    const goal = [size - 2, size - 2];
    g[goal[1]][goal[0]] = GOAL;
    if (g[start[1]][start[0]] !== EMPTY) continue;
    if (shortestPath(g, start, goal) < 0) continue;
    return { grid: g, start, goal, size, layout };
  }
  throw new Error('could not generate a solvable map');
}

export function shortestPath(g, [sx, sy], [gx, gy]) {
  const n = g.length, seen = new Set([sy * n + sx]);
  let frontier = [[sx, sy]], d = 0;
  while (frontier.length) {
    const next = [];
    for (const [x, y] of frontier) {
      if (x === gx && y === gy) return d;
      for (const [dx, dy] of DIRS) {
        const nx = x + dx, ny = y + dy, k = ny * n + nx;
        const t = g[ny]?.[nx];
        if (t === undefined || t === WALL || t === LAVA || seen.has(k)) continue;
        seen.add(k); next.push([nx, ny]);
      }
    }
    frontier = next; d++;
  }
  return -1;
}

export class Env {
  constructor(map, { maxSteps = 80, stepCost = 0.01 } = {}) {
    this.map = map; this.maxSteps = maxSteps; this.stepCost = stepCost; this.reset();
  }
  reset() { this.pos = [...this.map.start]; this.t = 0; this.done = false; return this.pos; }
  // BFS distance to the goal from every free cell (used only for potential-based shaping in training).
  distances() {
    if (this._dist) return this._dist;
    const n = this.map.size, d = Array.from({ length: n }, () => new Array(n).fill(Infinity));
    const [gx, gy] = this.map.goal; d[gy][gx] = 0;
    let q = [[gx, gy]];
    while (q.length) {
      const nq = [];
      for (const [x, y] of q) for (const [dx, dy] of DIRS) {
        const nx = x + dx, ny = y + dy, t = this.tile(nx, ny);
        if (t === WALL || t === LAVA || d[ny][nx] !== Infinity) continue;
        d[ny][nx] = d[y][x] + 1; nq.push([nx, ny]);
      }
      q = nq;
    }
    return (this._dist = d);
  }
  tile(x, y) { return this.map.grid[y]?.[x] ?? WALL; }
  step(a) {
    const [dx, dy] = DIRS[a];
    const nx = this.pos[0] + dx, ny = this.pos[1] + dy;
    const t = this.tile(nx, ny);
    this.t++;
    let reward = -this.stepCost, outcome = null;
    if (t !== WALL) this.pos = [nx, ny];
    if (t === LAVA) { reward = -1; outcome = 'lava'; }
    else if (t === GOAL) { reward = 1; outcome = 'goal'; }
    else if (this.t >= this.maxSteps) outcome = 'timeout';
    this.done = outcome !== null;
    return { pos: this.pos, reward, done: this.done, outcome, hitLava: t === LAVA };
  }
}

// Egocentric observation: one-hot tile type for every cell in a (2r+1)^2 window, plus
// the sign of the goal offset (4 features) and a bias. Absolute orientation (no turning).
export const VIEW_R = 2;
export const N_TILE = 4;
export const VIEW_CELLS = (2 * VIEW_R + 1) ** 2;
export const N_FEAT = VIEW_CELLS * N_TILE + 4 + 1;

export function observe(env) {
  const x = new Float64Array(N_FEAT);
  const [px, py] = env.pos;
  let c = 0;
  for (let dy = -VIEW_R; dy <= VIEW_R; dy++) {
    for (let dx = -VIEW_R; dx <= VIEW_R; dx++, c++) x[c * N_TILE + env.tile(px + dx, py + dy)] = 1;
  }
  const o = VIEW_CELLS * N_TILE;
  const [gx, gy] = env.map.goal;
  x[o] = gy < py ? 1 : 0; x[o + 1] = gx > px ? 1 : 0; x[o + 2] = gy > py ? 1 : 0; x[o + 3] = gx < px ? 1 : 0;
  x[N_FEAT - 1] = 1;
  return x;
}

export function viewKey(x) {
  let s = '';
  for (let c = 0; c < VIEW_CELLS; c++) for (let k = 0; k < N_TILE; k++) if (x[c * N_TILE + k]) { s += k; break; }
  return s;
}

// Index of the view cell adjacent to the agent in direction a (used by tests and diagnostics).
export function neighbourCell(a) {
  const [dx, dy] = DIRS[a];
  return (dy + VIEW_R) * (2 * VIEW_R + 1) + (dx + VIEW_R);
}
