# Road Lane Detection under Varying Conditions

Binary semantic segmentation of road lane markings under different time-of-day and weather conditions, combining multiple public datasets, image quality enhancement, a U-Net (ResNet-18 encoder) baseline model compared with Ultralytics YOLO26n-Sem, and an interactive Streamlit app. Integrated AI & Image Processing course project.

## Team
| Member | Area |
|---|---|
| Rith | Architecture, model training supervision, integration, release |
| Seyla | Data engineering & application pipeline |
| Phayuk | Image processing & dataset engineering |
| Phak | Evaluation & experimentation |
| Thorn | Streamlit application & offline testing |

## Setup
Python 3.12 (3.11 minimum). Exact versions are pinned in `requirements.txt`.

**Conda (recommended)**
```bash
conda env create -f environment.yml          # creates the "road-lane-detection" env (Python 3.12 + pinned packages)
conda activate road-lane-detection
```
Using an existing Conda env instead? It must be Python 3.11+; then `conda activate <env>` and `python -m pip install -r requirements.txt`.
Do not create a venv inside a Conda env.

**Without Conda (venv)**
```bash
python3.12 -m venv .venv && source .venv/bin/activate   # on macOS plain `python3` may be the system 3.9: too old
python -m pip install -r requirements.txt
```

**Then (both)**
```bash
cp configs/local.example.yaml configs/local.yaml   # edit your local data paths; this file is gitignored
pytest                                              # synthetic-sample contract tests; works from any folder
```

### Two machines, two environments
| | MacBook (M1 Pro, every member's laptop) | RTX 3090 workstation (Windows 11 + WSL2) |
|---|---|---|
| Used for | Code, tests, dataset inspection, Streamlit, CPU/MPS inference, tiny training runs on `samples/` | Full training, hyperparameter experiments, formal latency benchmarks |
| PyTorch | Pinned build from PyPI: CPU + MPS (`device: mps`) | Pinned version with CUDA (`device: 0`). Verified in S1-02, not yet |
| Data | Only the subset your card needs | Full processed dataset, inside the WSL2 filesystem (not `/mnt/c`, which is slow) |

Do not assume both machines have the same packages or acceleration. Record anything machine-specific in `docs/MODEL.md`.

## Data
Raw BDD100K and CULane live in the team's shared **Google Drive** (read-only for everyone). GitHub holds code and docs only.

```
Google Drive (raw, never edited) -> your local raw subset -> conversion (annotations.jsonl)
  -> validation -> mask rendering -> data/processed (C2) -> training and evaluation
```
- Copy only the subset your card needs. Nobody needs the full datasets on a laptop.
- Paths come from `configs/local.yaml` (`raw_data_root`, `bdd100k_dir`, `culane_dir`, ...). No absolute paths in code.
- Never commit images, masks, weights, Drive links or credentials. `samples/` holds synthetic images only.

Rules and per-member data needs: `docs/DATA_POLICY.md` and `docs/DATASETS.md`.

See the [dataset audit and pilot conversion commands](docs/DATASETS.md).

## Run (TODO — filled by owners)
- Build dataset: TODO(Seyla)
- Train: TODO(Rith)
- Evaluate: TODO(Phak)
- App: `streamlit run app/streamlit_app.py` — TODO(Thorn)

## Docs
`docs/PROJECT_PLAN.md` · `docs/ARCHITECTURE.md` · `docs/INTERFACES.md` · `docs/DATA_POLICY.md` · `docs/TEAM.md` · `docs/MODEL.md` · `docs/DECISIONS.md` · `docs/RISKS.md` · `docs/reports/TEMPLATE.md` · `CONTRIBUTING.md`

## Licences
Ultralytics is AGPL-3.0 (fine for this private academic project). BDD100K, CULane and Cityscapes are non-redistributable: do not publish their images, and keep dataset material out of the submission. See [dataset sources and licences](docs/SOURCES.md) for the terms of each source.
