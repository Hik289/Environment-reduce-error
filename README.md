<div align="center">

<h1>Ask the World Before Acting</h1>

<h3>Budgeted Environment Probing for World-Model Calibration</h3>

<p>
  Anonymous Authors
</p>

<p>
  <a href="https://arxiv.org/abs/2606.31422"><img src="https://img.shields.io/badge/arXiv-2606.31422-b31b1b.svg" alt="arXiv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT license"></a>
  <a href="requirements.txt"><img src="https://img.shields.io/badge/Python-3.9%2B-3776AB.svg" alt="Python 3.9+"></a>
</p>

<p align="center">
  <a href="#-key-contributions"><b>Key Contributions</b></a> &nbsp;·&nbsp;
  <a href="#-method"><b>Method</b></a> &nbsp;·&nbsp;
  <a href="#-benchmark"><b>Benchmark</b></a> &nbsp;·&nbsp;
  <a href="#-quick-start"><b>Quick Start</b></a> &nbsp;·&nbsp;
  <a href="#-reproducing-results"><b>Reproducing Results</b></a> &nbsp;·&nbsp;
  <a href="#-citation"><b>Citation</b></a>
</p>

</div>

<p align="center">
  <img src="assets/fig_overview.svg" width="96%" alt="EnvProbe overview: the agent ranks belief fields, decides whether a probe is warranted, reads the selected field from the environment, corrects its belief table, and replans.">
</p>

<p align="center">
  <sub><em>EnvProbe closes the loop between an LLM agent's belief table and the environment: risky or stale fields are scored, checked by probing the environment, and written back before the next action.</em></sub>
</p>

This repository contains the official code for **Ask the World Before Acting: Budgeted Environment Probing for World-Model Calibration**. The project studies environment probing as a control problem in long-horizon LLM agents: when an agent's internal world model may be stale, uncertain, or hallucinated, EnvProbe decides whether to act immediately or first ask the environment for targeted evidence.

The benchmark treats probe actions as costly. A probe improves belief calibration, but it consumes the same finite horizon as task actions. This makes hallucination reduction a budgeted decision rather than a free retrieval call.

## 📌 At A Glance

| Artifact review question | Entry point |
| :-- | :-- |
| **Research question** | When should a long-horizon agent spend budget probing the environment before acting? |
| **Core method** | EnvProbe frames environment queries as costly control actions that trade horizon budget for calibrated world-model belief. |
| **Included artifacts** | Probe policies, oracle baselines, stress registries, benchmark cells, smoke checks, and figure-generation scripts. |
| **Fast validation** | `bash examples/smoke_test.sh` |
| **Paper-scale reproduction** | `bash examples/reproduce_main.sh` and the `cells_registry.csv` cells. |

## ✨ Key Contributions

- **Closed-loop belief calibration.** Agents maintain structured beliefs and can issue local probes against the environment state while planning.
- **Budget-aware probe selection.** `envprobe_simple` scores candidate beliefs using criticality, staleness, uncertainty, and dependency role.
- **Three controlled worlds.** EnvProbe covers spatial state tracking, graph navigation, and long-chain procedural tool dependencies.
- **Paper-scale registry.** `cells_registry.csv` defines paired seeds, stress regimes, method roles, and reproduction layers.
- **Main reported finding.** The 4D score improves belief accuracy by **+11.76 pp** over Periodic-Probe on the Stage-D setting, while revealing an accuracy/success Pareto trade-off on long-chain procedural tasks.

## 🧩 Method

EnvProbe selects which belief field to verify by scoring each candidate belief:

```text
score(b) = criticality(b)
         + staleness(b)
         + (1 - confidence(b))
         + dependency_role(b)
```

If the best score exceeds the threshold and probe budget remains, the method probes the corresponding environment fact; otherwise, the agent acts. This makes the method sensitive to both epistemic risk and task structure.

The key implementation lives in:

- `src/methods/envprobe_simple.py` for the 4D scoring rule and ablations.
- `src/methods/envprobe_simple_cd.py` for the criticality + dependency variant.
- `src/environments/` for the three simulated worlds.
- `src/metrics/scorer.py` for belief accuracy, dependency accuracy, self-check, and task success metrics.

## 🌍 Benchmark

| Environment | Belief regime | Task family | Horizon |
| :-- | :-- | :-- | :-: |
| `ObjectStateWorld` | Spatial state | Find and pick up a goal object in a locked-room world. | 30 |
| `GraphNavWorld` | Spatial graph | Navigate to a target node through locked edges and keys. | 30 |
| `ToolDAGWorld` | Procedural dependencies | Execute a chain of tools to derive a target variable. | 30 |

All worlds expose the same environment interface: `reset`, `step_task_action`, `step_probe_action`, `get_observation`, `get_gold_state`, `available_task_actions`, and `available_probe_actions`.

## 🧭 Methods

| Method | Probe policy |
| :-- | :-- |
| `no_probe` | Always acts; never queries the environment. |
| `random_probe` | Randomly probes a valid probe target. |
| `periodic_probe` | Probes every fixed interval. |
| `self_uncertainty_probe` | Probes when the agent reports low confidence. |
| `envprobe_simple` | Scores beliefs with criticality, staleness, uncertainty, and dependency role. |
| `envprobe_simple_cd` | Uses only criticality and dependency role. |
| `envprobe_simple_minus_{c,s,u,d}` | Leave-one-dimension-out ablations. |
| `envprobe_judge` | Uses an LLM judge to decide probe versus act. |
| `oracle_probe` | Selects the belief with the largest belief-vs-gold mismatch. |
| `oracle_task_weighted` | Oracle variant weighted by task progress. |

## 🚀 Quick Start

```bash
cd envprobe
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run offline sanity checks that do not require an API key:

```bash
python src/scripts/anchor_3_determinism.py
python src/scripts/anchor_4_oracle_self_check.py
```

Run a small LLM smoke test:

```bash
export OPENAI_API_KEY=...

python -m src.scripts.run_smoke \
  --envs ObjectStateWorld ToolDAGWorld GraphNavWorld \
  --stress S2 \
  --methods no_probe periodic_probe envprobe_simple \
  --episodes 1 \
  --prefix smoke
```

Outputs are written to `experiments/`.

## 🧪 Reproducing Results

The registry file defines each experimental cell, including environment, stress regime, method, seed range, and role.

```bash
# 50-seed gate-A pilot across all three worlds.
python -m src.scripts.run_main \
  --registry cells_registry.csv \
  --layer gate_a \
  --prefix gate_a_pilot \
  --parallel 5 \
  --gate-a

# Stage-D main cells from the paper registry.
python -m src.scripts.run_main \
  --registry cells_registry.csv \
  --layer r3_stage_d \
  --prefix r3_stage_d \
  --parallel 8

# Full spine-primary sweep, n=220 paired seeds per cell.
python -m src.scripts.run_main \
  --registry cells_registry.csv \
  --layer spine_primary \
  --prefix spine_S2 \
  --parallel 8
```

Each run produces step-level JSONL logs, episode-level metrics, error logs, and checkpoint files under `experiments/`.

## 📁 Repository Structure

```text
envprobe/
|-- assets/
|   `-- fig_overview.svg
|-- examples/
|   |-- reproduce_main.sh
|   `-- smoke_test.sh
|-- src/
|   |-- agents/          # LLM prompts, parser, and agent wrapper
|   |-- environments/    # ObjectStateWorld, GraphNavWorld, ToolDAGWorld
|   |-- methods/         # Probe policies, ablations, and oracle baselines
|   |-- metrics/         # Step-level and episode-level scoring
|   |-- scripts/         # Runners, anchors, verification utilities
|   |-- tests/           # Regression and invariant tests
|   `-- utils/           # API client and JSONL logging
|-- cells_registry.csv
|-- config.yaml
|-- requirements.txt
|-- LICENSE
`-- README.md
```

## 🔌 Extending EnvProbe

To add a new world, subclass `src.environments.base.Environment` and implement the task action, probe action, observation, and gold-state methods.

To add a new probing method, subclass `src.methods.base.Method` and implement `decide(ctx) -> MethodDecision`.

To add a new metric, extend `src.metrics.scorer.score_step` or `src.metrics.scorer.score_episode` and include the field in the JSONL record.

## 📦 Artifact Notes

Reproduction notes are in [docs/ARTIFACT.md](docs/ARTIFACT.md): environment files, smoke checks, data boundaries, and paper-scale entry points.

## 🔁 Reproducibility Notes

- **Release.** Source code, configuration files, and runnable entry points are tracked here.
- **Runs.** Start with the smoke or quick-start commands before full grids; record commit hash, Python version, model/backend identifiers, seeds, and command-line arguments.
- **Data.** Large datasets, benchmark downloads, generated outputs, and API keys are not tracked. Use the data/configuration notes above to recreate or point to local copies.
- **Reporting.** Keep raw run folders fixed for paper-scale runs and regenerate tables or figures from logged artifacts with the listed scripts.

## 📝 Citation

```bibtex
@misc{song2026askworldactingbudgeted,
  title={Ask the World Before Acting: Budgeted Environment Probing for World-Model Calibration},
  author={Xinyuan Song},
  year={2026},
  eprint={2606.31422},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url={https://arxiv.org/abs/2606.31422}
}
```

## 📜 License

This project is released under the MIT License. See `LICENSE`.
