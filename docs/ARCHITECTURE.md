# System architecture

```
 RAW DATA (local / Google Drive — never in Git)
 ┌──────────────┐  ┌───────────────────┐  ┌──────────────────────────────┐
 │ BDD100K lane │  │ CULane subset     │  │ Cityscapes demoVideo/foggy   │
 │ labels+images│  │ .lines.txt+images │  │ (no lane labels: demo only)  │
 └──────┬───────┘  └────────┬──────────┘  └──────────────┬───────────────┘
        └── convert_bdd / convert_culane (Seyla)          │
                         ▼                                │
        annotations.jsonl  (C1: polylines, time, weather, sequence_id)
                         ▼                                │
        letterbox + render_mask (Phayuk)  →  build_dataset (Seyla)
                         ▼                                │
   data/processed/{images,masks}/{train,val,test} + data.yaml + manifest.csv
        │                    │                            │
        ▼                    ▼                            │
  quality.py report    enhance.py / histogram (Phayuk)    │
  (Phayuk)                   │                            │
                             ▼                            │
        train.py — U-Net + ResNet-18 (main) | YOLO26n-Sem (comparison), RTX 3090 (Rith)
                             │  results/runs/<run_id>, models/<run_id>.pt
                             ▼
                 infer.Predictor (Rith)   [mock.MockPredictor until then]
                             │
        pipeline.run(img, method, params, predictor) (Seyla) ◄─────┘
           │ enhanced, mask, overlay, prob|None, timings_ms
   ┌───────┴────────────────────┐
   ▼                            ▼
 evaluate / plot_curves /     app/streamlit_app.py (Thorn)
 benchmark (Phak)             upload · preview · enhancement + parameters ·
 → results/eval/*.csv         before/after · histogram · mask · overlay ·
   experiments.csv            inference time · download (offline)
```

## Module ownership

| Module | Owner | Contract |
|---|---|---|
| `src/convert_bdd.py`, `src/convert_culane.py`, `src/build_dataset.py` | Seyla | C1, C2, C3 |
| `src/pipeline.py` | Seyla | C6 |
| `src/masks.py`, `src/enhance.py`, `src/quality.py`, `src/classical.py` | Phayuk | C4 |
| `src/train.py`, `src/infer.py` | Rith | C5, C9 |
| `src/metrics.py`, `src/evaluate.py`, `src/plot_curves.py`, `src/benchmark.py` | Phak | C7, C8, C10 |
| `app/streamlit_app.py` | Thorn | uses C4, C6 |
| `src/mock.py` | shared (setup) | C5 mock |

## Model (D14, details in S1-02)
Main baseline: U-Net with a ResNet-18 encoder (plain PyTorch + torchvision). Comparison: Ultralytics YOLO26n-Sem, native `semantic` task, trained on the same data and splits and scored with the same metrics. The actual encoder/decoder, activation, loss and output of both are written to `docs/MODEL.md` by Rith — do not assume them.
