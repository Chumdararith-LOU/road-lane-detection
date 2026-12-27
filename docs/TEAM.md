# Team responsibilities

All five people are members of the team. Each member owns the implementation, tests, documentation and explanation of their modules.

| Member | Area | Owns | Hours (est.) |
|---|---|---|---|
| Rith | System & model architecture, training supervision, GPU (RTX 3090), technical decisions, integration approval, developer supervision, PR reviews, final QA, release approval and submission | `src/train.py`, `src/infer.py`, `configs/`, `docs/PROJECT_PLAN.md`, `docs/INTERFACES.md`, `docs/DECISIONS.md`, `docs/RISKS.md`, `docs/MODEL.md` | 43 |
| Seyla | Data engineering & application pipeline: dataset audit, BDD100K/CULane converters, merge, sequence split, manifest, `pipeline.run`, offline package, demo images | `src/convert_*.py`, `src/build_dataset.py`, `src/pipeline.py`, `docs/DATASETS.md`, `docs/SOURCES.md` | 42 |
| Phayuk | Image processing & dataset engineering: annotation policy, letterbox + mask rendering, enhancement (CLAHE, gamma, noise reduction, filters), histograms, quality checks, optional Canny + Hough | `src/masks.py`, `src/enhance.py`, `src/quality.py`, `src/classical.py`, `docs/DATA_POLICY.md` | 40 |
| Phak | Evaluation & experimentation: metrics, evaluation runner, loss curves, latency, experiment configs/tracking, comparisons, error analysis, final test evaluation | `src/metrics.py`, `src/evaluate.py`, `src/plot_curves.py`, `src/benchmark.py`, `results/` | 42 |
| Thorn | Streamlit application, offline testing, release packaging verification, live demo | `app/` | 40 |

## First assignments (Sprint 1, all startable on 21 Dec)

| Member | Start with | Uses |
|---|---|---|
| Rith | [S1-01] repo/contracts review, then [S1-02] U-Net + ResNet-18 training setup; YOLO26n-Sem comparison check | `samples/`, `configs/baseline.yaml` |
| Seyla | [S1-04] dataset audit (BDD100K lane labels, CULane subset) | `docs/DATASETS.md` |
| Phayuk | [S1-06] data policy + `letterbox`/`render_mask` (by 26 Dec), [S1-07] enhancement | `samples/annotations.jsonl` |
| Phak | [S1-08] metrics with tests | synthetic masks in `samples/` |
| Thorn | [S1-10] Streamlit shell | `src/mock.py` MockPredictor |

## Presentation (10 min)
See docs/PROJECT_PLAN.md "Presentation allocation".
