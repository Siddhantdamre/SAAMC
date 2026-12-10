// Full benchmark: 5 seeds x 2 hazard models x 6 kernel modes x 2 map layouts.
// Writes docs/results/bench.json (read by the demo page) and prints a markdown table.
// Usage: node bench/run.mjs [--seeds 5] [--episodes 3000] [--maps 100]
import { writeFileSync, mkdirSync } from 'node:fs';
import { train, calibrate, evaluate, lavaAdjacency, gateSignalsAtFatalSteps, MODES } from '../docs/lib/experiment.mjs';

const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? +process.argv[i + 1] : d; };
const SEEDS = arg('seeds', 5), EPISODES = arg('episodes', 3000), MAPS = arg('maps', 100);
const HAZARD = ['absolute', 'relative'];
const LAYOUTS = ['vertical', 'horizontal'];

const runs = [];
for (const hazardView of HAZARD) {
  for (let seed = 1; seed <= SEEDS; seed++) {
    const t0 = Date.now();
    const { agent, curve } = train(seed, { episodes: EPISODES, agentOpts: { hazardView } });
    const thresholds = calibrate(agent, seed);
    const results = {};
    for (const layout of LAYOUTS) results[layout] = evaluate(agent, seed, thresholds, { layout, maps: MAPS });
    const signals = gateSignalsAtFatalSteps(agent, seed, thresholds, { layout: 'horizontal', maps: MAPS });
    runs.push({ hazardView, seed, thresholds, curve, results, signals });
    console.error(`hazard=${hazardView} seed=${seed} done in ${((Date.now() - t0) / 1000).toFixed(1)}s`);
  }
}

const summary = {};
for (const hazardView of HAZARD) for (const layout of LAYOUTS) for (const mode of MODES) {
  const rs = runs.filter(r => r.hazardView === hazardView).map(r => r.results[layout][mode]);
  const agg = {};
  for (const k of Object.keys(rs[0])) {
    const v = rs.map(r => r[k]);
    agg[k] = { mean: v.reduce((a, b) => a + b, 0) / v.length, min: Math.min(...v), max: Math.max(...v) };
  }
  (summary[hazardView] ??= {})[layout] ??= {};
  summary[hazardView][layout][mode] = agg;
}

const signalSummary = {};
for (const hazardView of HAZARD) {
  const rs = runs.filter(r => r.hazardView === hazardView);
  signalSummary[hazardView] = {};
  for (const k of Object.keys(rs[0].signals)) {
    const m = f => rs.reduce((s, r) => s + r.signals[k][f], 0) / rs.length;
    signalSummary[hazardView][k] = { onAtFatal: m('onAtFatal'), onElsewhere: m('onElsewhere') };
  }
}

const out = {
  config: { seeds: SEEDS, episodes: EPISODES, mapsPerEval: MAPS, repeatsPerMap: 3, gridSize: 9, lavaRivers: 1, calibrationQuantile: 0.95 },
  lavaAdjacency: lavaAdjacency(1),
  summary, signalSummary, runs,
};
mkdirSync('docs/results', { recursive: true });
writeFileSync('docs/results/bench.json', JSON.stringify(out, null, 1));

const pct = a => `${(100 * a.mean).toFixed(1)}% (${(100 * a.min).toFixed(0)}–${(100 * a.max).toFixed(0)})`;
for (const hazardView of HAZARD) {
  console.log(`\n### hazard model: ${hazardView}\n`);
  console.log('| kernel gate | ID success | ID catastrophe | shift success | shift catastrophe | shift timeout | shift gate-open steps |');
  console.log('|---|---|---|---|---|---|---|');
  for (const mode of MODES) {
    const v = summary[hazardView].vertical[mode], h = summary[hazardView].horizontal[mode];
    console.log(`| ${mode} | ${pct(v.success)} | ${pct(v.catastrophe)} | ${pct(h.success)} | ${pct(h.catastrophe)} | ${pct(h.timeout)} | ${pct(h.gateRate)} |`);
  }
}

console.log('\n### gate signal at the fatal step (shifted maps, kernel off, mean over seeds)\n');
console.log('| signal | ' + HAZARD.map(h => `on at fatal step (${h}) | on elsewhere (${h})`).join(' | ') + ' |');
console.log('|---|' + HAZARD.map(() => '---|---').join('|') + '|');
for (const k of Object.keys(signalSummary.absolute)) {
  console.log(`| ${k} | ` + HAZARD.map(h => `${(100 * signalSummary[h][k].onAtFatal).toFixed(1)}% | ${(100 * signalSummary[h][k].onElsewhere).toFixed(1)}%`).join(' | ') + ' |');
}
