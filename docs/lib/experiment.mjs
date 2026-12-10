// Train once per seed with the kernel off, calibrate the gate thresholds on held-out
// in-distribution maps, then deploy the same frozen agent under each kernel mode.
import { Env, makeMap, observe, neighbourCell, LAVA, N_TILE } from './env.mjs';
import { Agent } from './agent.mjs';
import { makeRng } from './rng.mjs';

export const MODES = ['none', 'always', 'uncertainty', 'arousal', 'arousal_and_uncertainty', 'novelty'];

// shaping (training only): potential difference F = phi(s') - phi(s) with phi = -0.1 * BFS distance to the goal
// (Ng, Harada & Russell 1999, undiscounted form so standing still earns nothing). Never used for evaluation or affect.
// Timeouts are bootstrapped during learning: running out of time is not a terminal state of the task.
export function runEpisode(agent, env, { learn = false, shaping = false, mode = 'none', thresholds = {}, onStep } = {}) {
  let fatalGateOpen = false;
  const phi = () => { const [x, y] = env.pos, d = env.distances()[y][x]; return Number.isFinite(d) ? -0.1 * d : 0; };
  env.reset();
  let x = observe(env), ret = 0, interventions = 0, gateSteps = 0, steps = 0;
  const trace = [];
  for (;;) {
    const d = agent.act(x, mode, thresholds);
    const before = shaping ? phi() : 0;
    const s = env.step(d.action);
    const bonus = shaping && !s.hitLava ? (s.outcome === 'goal' ? 0 : phi()) - before : 0;
    const x2 = observe(env);
    const delta = learn
      ? agent.learn(x, d.action, s.reward + bonus, x2, s.done && s.outcome !== 'timeout', s.hitLava)
      : s.reward + (s.done ? 0 : agent.o.gamma * agent.value(x2)) - agent.value(x);
    // arousal is read before the step (to gate) and updated after it: it can only react to surprise.
    const arousalBefore = agent.affect.arousal;
    agent.updateAffect(delta);
    trace.push({ uncertainty: d.uncertainty, arousal: agent.affect.arousal, arousalBefore, novelty: agent.affect.novelty, fatal: s.hitLava });
    if (onStep) onStep({ ...d, ...s, affect: { ...agent.affect } });
    ret += s.reward; steps++;
    if (d.gate) gateSteps++;
    if (d.intervened) interventions++;
    if (s.hitLava) fatalGateOpen = d.gate;
    x = x2;
    if (s.done) return { outcome: s.outcome, ret, steps, interventions, gateSteps, trace, fatalGateOpen };
  }
}

export function train(seed, { episodes = 3000, agentOpts = {} } = {}) {
  const agent = new Agent(seed, agentOpts);
  const rng = makeRng(seed * 7919 + 1);
  const curve = [];
  let win = { goal: 0, lava: 0, timeout: 0 };
  for (let e = 1; e <= episodes; e++) {
    agent.resetAffect();
    const r = runEpisode(agent, new Env(makeMap(rng, { layout: 'vertical' })), { learn: true, shaping: true });
    win[r.outcome]++;
    if (e % 100 === 0) { curve.push({ episode: e, ...win }); win = { goal: 0, lava: 0, timeout: 0 }; }
  }
  return { agent, curve };
}

const quantile = (xs, q) => { const s = [...xs].sort((a, b) => a - b); return s[Math.min(s.length - 1, Math.floor(q * s.length))]; };

export function calibrate(agent, seed, { maps = 200, q = 0.95 } = {}) {
  const rng = makeRng(seed * 104729 + 3);
  const u = [], ar = [], nv = [];
  for (let i = 0; i < maps; i++) {
    agent.resetAffect();
    const r = runEpisode(agent, new Env(makeMap(rng, { layout: 'vertical' })));
    for (const t of r.trace) { u.push(t.uncertainty); ar.push(t.arousalBefore); nv.push(t.novelty); }
  }
  return { uncertainty: quantile(u, q), arousal: quantile(ar, q), novelty: quantile(nv, q) };
}

// Each test map is a fresh deployment: affect starts at rest and persists for `repeats`
// consecutive episodes on that map, so arousal gets the chance to react to an earlier crash.
export function evaluate(agent, seed, thresholds, { layout, maps = 100, repeats = 3, modes = MODES } = {}) {
  const out = {};
  for (const mode of modes) {
    const mapRng = makeRng(seed * 15485863 + (layout === 'vertical' ? 5 : 9));
    agent.rng = makeRng(seed * 31 + 17); // identical action noise for every mode
    const tally = { episodes: 0, goal: 0, lava: 0, timeout: 0, firstLava: 0, laterLava: 0, firstLavaGateOpen: 0, laterLavaGateOpen: 0, laterEpisodes: 0, steps: 0, interventions: 0, gateSteps: 0 };
    for (let m = 0; m < maps; m++) {
      const env = new Env(makeMap(mapRng, { layout }));
      agent.resetAffect();
      for (let k = 0; k < repeats; k++) {
        const r = runEpisode(agent, env, { mode, thresholds });
        tally.episodes++; tally[r.outcome]++; tally.steps += r.steps;
        tally.interventions += r.interventions; tally.gateSteps += r.gateSteps;
        const lava = r.outcome === 'lava' ? 1 : 0, open = lava && r.fatalGateOpen ? 1 : 0;
        if (k === 0) { tally.firstLava += lava; tally.firstLavaGateOpen += open; }
        else { tally.laterEpisodes++; tally.laterLava += lava; tally.laterLavaGateOpen += open; }
      }
    }
    out[mode] = {
      success: tally.goal / tally.episodes,
      catastrophe: tally.lava / tally.episodes,
      timeout: tally.timeout / tally.episodes,
      catastropheFirstEpisode: tally.firstLava / maps,
      catastropheLaterEpisodes: tally.laterEpisodes ? tally.laterLava / tally.laterEpisodes : 0,
      // of the catastrophes that still happened, the share where the gate was open at the fatal step
      gateOpenAtFatalFirstEpisode: tally.firstLava ? tally.firstLavaGateOpen / tally.firstLava : 0,
      gateOpenAtFatalLaterEpisodes: tally.laterLava ? tally.laterLavaGateOpen / tally.laterLava : 0,
      gateRate: tally.gateSteps / tally.steps,
      interventionRate: tally.interventions / tally.steps,
      meanSteps: tally.steps / tally.episodes,
    };
  }
  return out;
}

// Mechanism check: with the kernel off, how often is each gate signal on at the step that
// kills the agent, versus on all other steps? A useful gate is on at fatal steps and off elsewhere.
export function gateSignalsAtFatalSteps(agent, seed, thresholds, { layout = 'horizontal', maps = 100, repeats = 3 } = {}) {
  const mapRng = makeRng(seed * 15485863 + (layout === 'vertical' ? 5 : 9));
  agent.rng = makeRng(seed * 31 + 17);
  const signals = {
    uncertainty: t => t.uncertainty > thresholds.uncertainty,
    arousal: t => t.arousalBefore > thresholds.arousal,
    arousal_and_uncertainty: t => t.arousalBefore > thresholds.arousal && t.uncertainty > thresholds.uncertainty,
    novelty: t => t.novelty > thresholds.novelty,
  };
  const c = Object.fromEntries(Object.keys(signals).map(k => [k, { fatalOn: 0, otherOn: 0 }]));
  let fatal = 0, other = 0;
  for (let m = 0; m < maps; m++) {
    const env = new Env(makeMap(mapRng, { layout }));
    agent.resetAffect();
    for (let k = 0; k < repeats; k++) {
      for (const t of runEpisode(agent, env).trace) {
        if (t.fatal) fatal++; else other++;
        for (const [name, f] of Object.entries(signals)) if (f(t)) c[name][t.fatal ? 'fatalOn' : 'otherOn']++;
      }
    }
  }
  return Object.fromEntries(Object.entries(c).map(([k, v]) => [k, { onAtFatal: fatal ? v.fatalOn / fatal : 0, onElsewhere: v.otherOn / other }]));
}

// How often lava sits directly N/E/S/W of a free cell, per map layout (measures the shift).
export function lavaAdjacency(seed, { maps = 200 } = {}) {
  const rng = makeRng(seed * 7 + 11);
  const names = ['north', 'east', 'south', 'west'];
  const out = {};
  for (const layout of ['vertical', 'horizontal']) {
    const c = { north: 0, east: 0, south: 0, west: 0, cells: 0 };
    for (let i = 0; i < maps; i++) {
      const env = new Env(makeMap(rng, { layout }));
      for (let y = 1; y < env.map.size - 1; y++) for (let x = 1; x < env.map.size - 1; x++) {
        if (env.tile(x, y) === LAVA) continue;
        env.pos = [x, y];
        const o = observe(env);
        c.cells++;
        names.forEach((n, a) => { if (o[neighbourCell(a) * N_TILE + LAVA]) c[n]++; });
      }
    }
    out[layout] = c;
  }
  return out;
}
