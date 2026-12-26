# Road Lane Detection under Varying Conditions

Binary semantic segmentation of road lane markings under different time-of-day and weather conditions, combining multiple public datasets, image quality enhancement, an Ultralytics YOLO26n-Sem model and an interactive Streamlit app. Integrated AI & Image Processing course project.

## Team
| Member | Area |
|---|---|
| Rith | Architecture, model training supervision, integration, release |
| Seyla | Data engineering & application pipeline |
| Phayuk | Image processing & dataset engineering |
| Phak | Evaluation & experimentation |
| Thorn | Streamlit application & offline testing |

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp configs/local.example.yaml configs/local.yaml   # then edit your local paths
pytest                                              # checks the synthetic samples
```
On the RTX 3090 (WSL2), install the CUDA build of the pinned torch/torchvision versions from the PyTorch index first.

## Data
Datasets live only in local `data/` (gitignored) or private team storage. Never commit images, masks or weights. `samples/` contains synthetic images only.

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
