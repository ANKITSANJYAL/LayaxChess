# LaneRunner × Laya

**Fine-tuning a one-pass decision model to play a real-time game, and measuring what it gives up against exact search.**

**[Project page](https://ankitsanjyal.github.io/LayaxChess/)** · **[Report](REPORT.md)** · **[Data card](docs/data_card.md)**

We fine-tune [Laya](https://huggingface.co/convaiinnovations/laya), a ModernBERT-large *decision model*
(state + typed question in → one probability per option out, in a single forward pass), to play
**LaneRunner**, a headless 3-lane endless runner we built for this study. An exact planner provides
soft labels and a perfect reference. We report offline accuracy, survival over whole unseen levels,
a real-time race in which slow thinking costs ticks, calibration, latency and cost per decision.
Negative results are included.

<p align="center">
  <img src="docs/report/demo.gif" alt="Real-time 3D demo: zero-shot Laya, fine-tuned Laya and the planner on the same unseen level" width="100%">
</p>
<p align="center"><sub>Unseen level 500009 in real time (the fine-tuned model's median level, chosen by rule). Left: zero-shot Laya crashes at row 7.
Middle: fine-tuned Laya (44 ms/decision); it reaches row 230. Right: the 10-row planner finishes the level.
<b><a href="https://ankitsanjyal.github.io/LayaxChess/">▶ Project page with the interactive 3D replay</a></b> (three full levels, four policies, real-time speed; source: <a href="docs/report/replay.html"><code>docs/report/replay.html</code></a>, also works offline).</sub></p>

## Key results
Deployed model = R2 representation, fine-tuned 2 epochs, plus one DAgger epoch and a fitted temperature (T = 1.31).
50 unseen levels per condition, 300 rows each; OOD = faster levels with unseen obstacle patterns.

| policy | optimal-move rate (test) | fatal-move rate | mean distance (in-dist) | crash rate | mean distance (OOD) | latency p50 |
|---|---|---|---|---|---|---|
| always stay | 0.675 | 0.251 | 10.4 | 1.00 | 8.3 | — |
| hand-written heuristic | 0.921 | 0.009 | 104.0 | 0.94 | 63.7 | 0.01 ms |
| Laya zero-shot | 0.668 | 0.259 | 10.4 | 1.00 | 8.3 | 43 ms (MPS) |
| **Laya fine-tuned (ours)** | **0.996** | **0.002** | **203.5** | 0.68 | **96.6** | **6 ms** (4090) / 44 ms (MPS) |
| exact planner, same 10-row window | 1.000* | 0.000* | 300.0 | 0.00 | 300.0 | 0.12 ms |

<sub>* by definition: the planner produces the labels.</sub>

1. **Fine-tuning works:** optimal-move rate 0.67 → 0.996, and survival about 2× the heuristic.
2. **It still crashes on most levels:** small per-move errors add up over 300 moves, and more so in states its own mistakes lead to (distribution shift). OOD levels end in a crash 100 % of the time.
3. **The information is there:** an exact search over the same visible window never crashes, so the model's failures come from learning, not from what it can see.
4. **Real time punishes slow thinking:** at ≥ 300 ms per decision the fine-tuned model is no better than "always stay". On CPU (103 ms), OOD distance falls from 94 to 31 rows.
5. **Calibrated against its labels** (ECE 0.006 on the soft-label event). The large best-move ECE (0.55) is caused by tied moves, not overconfidence.
6. **Cost:** about $0.51 per 1M decisions batched on an RTX 4090. The whole project used ≈ $2.45 of GPU time.

Full tables, figures, the R1 vs R2 ablation, the 20 worst confident errors, limitations and a
System 1 vs System 2 discussion: **[REPORT.md](REPORT.md)**.

<p align="center"><img src="docs/report/figures/race_latency.png" alt="Distance vs thinking time per decision" width="70%"></p>

## Method
```mermaid
flowchart LR
  G["LaneRunner engine<br/>seeded levels, 3 lanes"] --> W["visible window<br/>next 10 rows + pose"]
  G --> P["exact planner<br/>10-row search"]
  W --> E["text encoding<br/>R2: runner-centred words"]
  P --> L["soft labels<br/>ties share mass"]
  E --> F["fine-tune Laya<br/>2 epochs + 1 DAgger epoch"]
  L --> F
  F --> C["temperature fit<br/>on validation"]
  C --> X["evaluation<br/>offline · closed loop · real time"]
```
- **Game:** five moves (left, right, jump, duck, stay). Trains and walls require a lane change, hurdles a jump, gates a duck.
  The game speeds up from 4 to 7 ticks/s (OOD: 8 to 14). See [docs/01_game.md](docs/01_game.md).
- **No leakage:** models see only the visible window. A test scrambles every hidden row and checks that the
  inputs do not change ([tests/test_obs.py](tests/test_obs.py)).
- **Data:** ~50k planner-labelled states with ε-random detours (so recovery states are covered), split by level seed
  into train / val / test / OOD ([data card](docs/data_card.md)).
- **Real-time rule:** while a policy thinks, the world keeps ticking. Ticks that pass before its answer
  is ready run with no new input ([docs/03_metrics.md](docs/03_metrics.md)).

## Reproduce
Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). A CUDA GPU is optional; every step runs on CPU or Apple MPS (training is slow there).
```bash
uv sync -q --extra dev
uv run pytest -q -m "not slow"                                                     # 62 fast tests, < 10 s
uv run python -m lanerunner.data.build --config configs/data/stage2.yaml           # dataset (deterministic)
uv run python -m lanerunner.train.finetune --config configs/train/r2.yaml          # fine-tune (GPU recommended)
uv run python -m lanerunner.eval.run --config configs/eval/stage6_race.yaml        # real-time race
uv run python -m lanerunner.render.demo --config configs/render/demo.yaml          # GIF + 3D replay page
```
Every run writes `runs/<timestamp>_<name>/{config.yaml, log.txt, metrics.json, git_hash}`, and every script is
seeded and driven by a YAML config. The full sequence of stages and commands is in the stage write-ups below.

## Repository layout
| path | contents |
|---|---|
| `src/lanerunner/game/` | engine, seeded level generator, real-time tick rule |
| `src/lanerunner/planner/` | exact dynamic-programming planner (labels and reference policy) |
| `src/lanerunner/obs/` | visible window and text encodings (R1 grid, R2 runner-centred) |
| `src/lanerunner/data/` | dataset build, DAgger relabelling |
| `src/lanerunner/train/` | fine-tuning loop, temperature calibration |
| `src/lanerunner/eval/` | offline / closed-loop / real-time evaluation, latency benchmark, worst errors, figures |
| `src/lanerunner/render/` | 2D frames, 3D chase-camera renderer, demo + replay page |
| `configs/` | every experiment as YAML |
| `docs/` | plan, per-stage write-ups (`01_`…`05_`), metrics glossary, data card, research notes |
| `docs/report/` | report figures, demo GIF/WebP, interactive replay page |
| `tests/` | unit and integration tests (`-m slow` marks the long ones) |

Stage write-ups: [plan](docs/00_plan.md) · [1 game + planner](docs/01_game.md) · [2 data](docs/02_data.md) ·
[3 metrics + baselines](docs/03_metrics.md) · [4 fine-tune](docs/04_finetune.md) · [5 calibration + DAgger](docs/05_calibrate_dagger.md) · [6 report](REPORT.md).

## Limitations
LaneRunner is a toy domain with a perfect simulator. Absolute numbers do not transfer to real tasks.
Each training arm has one seed, and each closed-loop condition has 50 levels (standard error of mean distance ≈ ±13 rows).
OOD play is unsolved. No LLM baseline was run; its latency is simulated. Details: [REPORT.md § Limitations](REPORT.md#limitations).

## Status
| stage | status |
|---|---|
| 0–5: plan, game, data, baselines, fine-tune, calibration + DAgger | done |
| 6: benchmark report + demo | done (this README, [REPORT.md](REPORT.md)) |
| 7: ONNX export + NoulXP package | planned |
| 8: model card + publication | planned |
| 9: RL phase with a proper-scoring-rule reward (optional) | not started |

## Citation
```bibtex
@misc{lanerunner_laya_2026,
  title  = {LaneRunner x Laya: Fine-tuning a One-Pass Decision Model for Real-Time Play},
  author = {Sanjyal, Ankit},
  year   = {2026},
  url    = {https://github.com/ANKITSANJYAL/LayaxChess}
}
```

## License
Code and synthetic data in this repository: [Apache-2.0](LICENSE). Laya model weights and code: Apache-2.0, by their authors.

## Acknowledgements
Built on [Laya](https://huggingface.co/convaiinnovations/laya) by ConvAI Innovations (Apache-2.0), which we use for the
model, tokenizer and training utilities. All game data is synthetic and generated by this repository.
