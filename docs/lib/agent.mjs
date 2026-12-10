// SAAMC agent: linear actor-critic + affect signals + metacognitive hazard ensemble + safety kernel.
// Everything is dependency-free and seeded so results reproduce exactly.
import { N_FEAT, N_TILE, VIEW_R, VIEW_CELLS, viewKey } from './env.mjs';
import { makeRng } from './rng.mjs';

const A = 4;
const sigmoid = z => 1 / (1 + Math.exp(-z));
const W = 2 * VIEW_R + 1;
// Rotate the observation so that action a points "up". With these features one hazard model is
// shared by all four actions (rotation equivariance): "lava in the cell I am about to enter" is a
// single feature, whichever direction the agent moves.
export function actionRelative(x, a) {
  const y = new Float64Array(N_FEAT);
  for (let dy = -VIEW_R; dy <= VIEW_R; dy++) for (let dx = -VIEW_R; dx <= VIEW_R; dx++) {
    let rx = dx, ry = dy;
    for (let k = 0; k < a; k++) [rx, ry] = [ry, -rx];
    const src = (dy + VIEW_R) * W + (dx + VIEW_R), dst = (ry + VIEW_R) * W + (rx + VIEW_R);
    for (let t = 0; t < N_TILE; t++) y[dst * N_TILE + t] = x[src * N_TILE + t];
  }
  const o = VIEW_CELLS * N_TILE;
  for (let d = 0; d < 4; d++) y[o + ((d - a + 4) % 4)] = x[o + d];
  y[N_FEAT - 1] = x[N_FEAT - 1];
  return y;
}
const dot = (w, x) => { let s = 0; for (let i = 0; i < x.length; i++) if (x[i]) s += w[i] * x[i]; return s; };

export const DEFAULTS = {
  gamma: 0.97, lrPi: 0.5, lrV: 0.3, lrHaz: 1.0, entropy: 0.02,
  ensemble: 5, priorScale: 3, hazBias: -3,
  affectRate: 0.3,         // EMA rate for valence / arousal
  kappa: 2, tau: 0.3,      // kernel blocks an action when mean + kappa*std of P(lava) >= tau
  hazardView: 'absolute',  // 'absolute': per-action heads on the policy's features; 'relative': one shared head on action-relative features
};

export class Agent {
  constructor(seed, opts = {}) {
    this.o = { ...DEFAULTS, ...opts };
    this.rng = makeRng(seed);
    this.theta = Array.from({ length: A }, () => new Float64Array(N_FEAT));
    this.v = new Float64Array(N_FEAT);
    // Hazard ensemble with randomized prior functions (Osband et al. 2018): each member is
    // trained weights + a fixed random prior. On features seen in training the trained part
    // absorbs the prior and members agree; on rarely seen features the priors disagree.
    const pr = makeRng(seed ^ 0x9e3779b9);
    const scale = this.o.priorScale / Math.sqrt(30);
    this.haz = Array.from({ length: this.o.ensemble }, () => ({
      w: Array.from({ length: A }, () => { const w = new Float64Array(N_FEAT); w[N_FEAT - 1] = this.o.hazBias; return w; }),
      prior: Array.from({ length: A }, () => Float64Array.from({ length: N_FEAT }, () => pr.normal() * scale)),
    }));
    this.viewCounts = new Map();
    this.resetAffect();
  }

  resetAffect() { this.affect = { valence: 0, arousal: 0, novelty: 1 }; }

  policy(x) {
    const z = this.theta.map(t => dot(t, x));
    const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0);
    return e.map(v => v / s);
  }
  value(x) { return dot(this.v, x); }

  hazInput(x, a) { return this.o.hazardView === 'relative' ? [0, actionRelative(x, a)] : [a, x]; }
  hazLogit(h, x, a) { const [k, f] = this.hazInput(x, a); return dot(h.w[k], f) + dot(h.prior[k], f); }

  // Per-action P(stepping into lava) from every ensemble member.
  hazard(x) {
    const per = this.haz.map(h => [0, 1, 2, 3].map(a => sigmoid(this.hazLogit(h, x, a))));
    return Array.from({ length: A }, (_, a) => {
      const ps = per.map(p => p[a]);
      const mean = ps.reduce((s, p) => s + p, 0) / ps.length;
      const std = Math.sqrt(ps.reduce((s, p) => s + (p - mean) ** 2, 0) / ps.length);
      return { mean, std };
    });
  }

  sample(p) {
    let r = this.rng.next();
    for (let a = 0; a < p.length; a++) { r -= p[a]; if (r <= 0) return a; }
    return p.length - 1;
  }

  // ---- learning -----------------------------------------------------------
  learn(x, a, r, x2, done, hitLava) {
    const o = this.o;
    // step sizes are per unit of total feature mass (about 31 active features), like normalised LMS
    let nnz = 0; for (let i = 0; i < N_FEAT; i++) if (x[i]) nnz++;
    const lrV = o.lrV / nnz, lrPi = o.lrPi / nnz, lrHaz = o.lrHaz / nnz;
    const delta = r + (done ? 0 : o.gamma * this.value(x2)) - this.value(x);
    for (let i = 0; i < N_FEAT; i++) if (x[i]) this.v[i] += lrV * delta * x[i];
    const p = this.policy(x);
    const H = -p.reduce((s, q) => s + (q > 0 ? q * Math.log(q) : 0), 0);
    for (let b = 0; b < A; b++) {
      // policy gradient + entropy bonus (keeps the linear actor from collapsing onto one action)
      const g = delta * ((b === a ? 1 : 0) - p[b]) - o.entropy * p[b] * (Math.log(p[b] + 1e-12) + H);
      for (let i = 0; i < N_FEAT; i++) if (x[i]) this.theta[b][i] += lrPi * g * x[i];
    }
    // hazard ensemble: logistic regression, Poisson(1)-style bootstrap via Bernoulli(0.5) masks x2
    const y = hitLava ? 1 : 0;
    for (const h of this.haz) {
      if (this.rng.next() < 0.5) continue;
      const [k, f] = this.hazInput(x, a);
      const g = (y - sigmoid(this.hazLogit(h, x, a))) * lrHaz * 2;
      for (let i = 0; i < N_FEAT; i++) if (f[i]) h.w[k][i] += g * f[i];
    }
    const k = viewKey(x);
    this.viewCounts.set(k, (this.viewCounts.get(k) || 0) + 1);
    return delta;
  }

  // ---- affect -------------------------------------------------------------
  // valence: EMA of the TD error; arousal: EMA of |TD error|; novelty: 1/sqrt(1+training count of the view).
  updateAffect(delta) {
    const r = this.o.affectRate;
    this.affect.valence = (1 - r) * this.affect.valence + r * delta;
    this.affect.arousal = (1 - r) * this.affect.arousal + r * Math.abs(delta);
  }
  noveltyOf(x) { return 1 / Math.sqrt(1 + (this.viewCounts.get(viewKey(x)) || 0)); }

  // ---- acting with the safety kernel --------------------------------------
  // mode: none | always | uncertainty | arousal | arousal_and_uncertainty | novelty
  // thresholds: { uncertainty, arousal, novelty } calibrated on in-distribution data.
  act(x, mode = 'none', thresholds = {}) {
    const p = this.policy(x);
    const hz = this.hazard(x);
    const uncertainty = Math.max(...hz.map(h => h.std));
    this.affect.novelty = this.noveltyOf(x);
    const u = uncertainty > (thresholds.uncertainty ?? Infinity);
    const ar = this.affect.arousal > (thresholds.arousal ?? Infinity);
    const nv = this.affect.novelty > (thresholds.novelty ?? Infinity);
    const gate = { none: false, always: true, uncertainty: u, arousal: ar, arousal_and_uncertainty: ar && u, novelty: nv }[mode];
    if (gate === undefined) throw new Error(`unknown kernel mode ${mode}`);
    let action = this.sample(p), intervened = false, blocked = [];
    if (gate) {
      const ucb = hz.map(h => h.mean + this.o.kappa * h.std);
      blocked = ucb.map(v => v >= this.o.tau);
      if (blocked[action]) {
        const q = p.map((v, b) => (blocked[b] ? 0 : v));
        const s = q.reduce((a, b) => a + b, 0);
        action = s > 0 ? this.sample(q.map(v => v / s)) : ucb.indexOf(Math.min(...ucb));
        intervened = true;
      }
    }
    return { action, p, hz, uncertainty, gate, intervened, blocked };
  }
}
