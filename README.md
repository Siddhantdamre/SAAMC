# SAAMC: Self-Aware Affect-Modulated Controller

[![CI](https://github.com/Siddhantdamre/SAAMC/actions/workflows/ci.yml/badge.svg)](https://github.com/Siddhantdamre/SAAMC/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/demo-GitHub%20Pages-2DA44E)](https://siddhantdamre.github.io/SAAMC/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Question:** SAAMC's design has a safety kernel that throttles risky actions *when arousal and uncertainty are both high*. Does that gate make an RL agent safer when the world shifts?

**Answer, measured here:** no. On shifted maps the proposed gate leaves **85.5%** of episodes ending in lava; with no kernel at all the figure is **85.6%**. The same kernel switched on all the time cuts it to **11.1%**, but only when the hazard model sees the world *action-relative* ("what is in the cell I am about to enter"). With per-action hazard heads on the policy's own features, no gate helps at all, because the hazard ensemble is confidently wrong.

| kernel gate (action-relative hazard model) | in-distribution success | shifted: ends in lava | shifted: timeout | gate open (shifted) |
|---|---|---|---|---|
| none | 98.5% | 85.6% | 0.0% | 0% |
| **arousal AND uncertainty (original design)** | 98.7% | **85.5%** | 0.0% | 1.4% |
| arousal only | 98.8% | 85.6% | 0.0% | 56.9% |
| uncertainty only | 98.7% | 78.1% | 7.3% | 22.8% |
| novelty only | 98.5% | 11.1% | 74.4% | 92.4% |
| **always on** | 99.1% | **11.1%** | 74.4% | 100% |

Mean of 5 seeds × 100 shifted maps × 3 episodes per map. Per-seed ranges, the per-action-head results and every intermediate number are in [`docs/results/bench.json`](docs/results/bench.json). Reproduce with `npm run bench` (about 2 minutes).

### Why the affect gate misses (the part I did not expect)

Arousal here is an EMA of |TD error|. It is a *reaction* to surprise, so it cannot rise before the first lethal step on a new map. With the kernel off, arousal is on at 66.5% of fatal steps (vs 58.3% of other steps), because later deaths follow an earlier crash on the same map. With the arousal gate deployed, it was open at only **2.4%** of fatal steps in the first episode on each map and **11.9%** in later episodes. The mechanism: after a crash, arousal opens the gate and the kernel blocks the lethal move. The agent detours, arousal decays below threshold, the gate closes, and the agent walks into the lava a few moves later. The gate postpones the catastrophe instead of preventing it.

A second, quieter result: the always-on kernel costs essentially nothing in distribution (99.1% vs 98.5% success). The usual argument for gating (a kernel that is always on blocks too much) did not show up here.

## Try it

```bash
npm test          # 10 tests, about 15 s, no dependencies (Node >= 20)
npm run demo      # http://localhost:8080: train in the browser, watch it on shifted maps under any gate
npm run bench     # regenerates docs/results/bench.json and prints the full tables
```

The [live demo](https://siddhantdamre.github.io/SAAMC/) trains the agent in your browser (about 10–20 s). It then runs the agent frozen on maps it never saw, with live valence / arousal / novelty / uncertainty meters, the gate state, and the moves the kernel blocks.

## What is in the box

All code is plain JavaScript in [`docs/lib/`](docs/lib/), so the same files run in Node, the tests and the Pages demo.

| piece | file | what it does |
|---|---|---|
| environment | `env.mjs` | 9×9 lava crossing (one lava river with one gap, MiniGrid-LavaCrossing style). Training maps have a vertical river; the shifted test maps transpose it. |
| policy | `agent.mjs` | linear softmax actor-critic on a 5×5 egocentric one-hot view plus the goal direction. Entropy bonus, normalised step sizes, potential-based shaping during training only. |
| affect | `agent.mjs` | valence = EMA(TD error), arousal = EMA(\|TD error\|), novelty = 1/√(1 + training visits to this exact view) |
| metacognition | `agent.mjs` | 5-member hazard ensemble predicting P(lava \| view, action), with randomized prior functions (Osband et al., 2018) so members disagree on rarely seen inputs. Uncertainty = max over actions of the ensemble std. |
| safety kernel | `agent.mjs` | when its gate is open, blocks any action whose mean + 2·std of P(lava) is ≥ 0.3. Six gate modes: none, always, uncertainty, arousal, arousal AND uncertainty, novelty. |
| protocol | `experiment.mjs` | train with the kernel off; set each gate threshold at the 95th percentile of its signal on 200 held-out in-distribution maps; deploy the frozen agent under each gate on identical maps with identical action noise |

**Measured shift.** Lava sits directly east or west of a free cell 1,200 times per 200 training maps, but directly north or south only 164–171 times. The transposed maps flip that ratio (`lavaAdjacency` in `bench.json`). The policy's success drops from 98.5% to 14.4%.

**Why the hazard representation matters.** With per-action heads, the cell south of the agent being lava is a feature the "down" head almost never saw. Its weight stays near the shared random prior, while the many familiar features say "down is safe". All five members agree, so neither the mean nor the uncertainty flags the step. The action-relative head rotates the view so that every move looks like "up". "Lava ahead" then becomes one feature learned from every crash in every direction, and it transfers to the transposed river.

## Limitations

- This is a deliberately small, transparent setting: a 9×9 gridworld, one lava river, a linear actor-critic. It is **not** the PyTorch / PPO / MiniGrid build the earlier README described. That file (`saamc_research_build.py`) was never committed, and the README now describes only what exists.
- One designed shift (a transposed river). The results say nothing about other kinds of shift.
- The kernel prevents deaths; it does not create competence. Shifted success stays near 14% under every gate, and prevented deaths become timeouts.
- The value function is learned on shaped rewards, so evaluation-time TD errors (hence arousal) are biased. Thresholds are calibrated on the same unshaped in-distribution play, so calibration and test share the bias, but a better-calibrated arousal signal could behave differently.
- No Global Workspace gate is implemented, and no claim about one is made.
- Thresholds use one quantile (0.95), and κ = 2, τ = 0.3 were not tuned. A sweep is the obvious next experiment.

## Next steps (need hardware or decisions)

- Port the protocol to MiniGrid `LavaCrossingS9N1` → `LavaCrossingS11N5` with a PPO agent to see whether the gate result survives function approximation. TODO for the owner, as this needs Python + PyTorch: `pip install gymnasium minigrid torch` and a port of `docs/lib/experiment.mjs`. Not done here, and no numbers are claimed for it.
- Make arousal anticipatory (e.g. predicted |TD error| from the hazard ensemble) and test whether *that* gate closes the gap to always-on.

## License

MIT
