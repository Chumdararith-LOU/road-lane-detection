# Decision log

Add a row for every decision that affects more than one member.

| ID | Date | Decision | Reason |
|---|---|---|---|
| D1 | 2026-12-20 | Topic: lane detection only (binary semantic segmentation) | Matches course Project 2 |
| D2 | 2026-12-20 | (Superseded by D14) Primary model: native Ultralytics YOLO26n-Sem. Fallback: U-Net + ResNet-18. Canny + Hough is optional | Lead decision. Early validation is in S1-02 |
| D3 | 2026-12-20 | Data: BDD100K + CULane subset. Cityscapes for qualitative demos only | Cityscapes has no lane labels |
| D4 | 2026-12-20 | Data policy per DATA_POLICY.md (letterbox, 5 px, 255 ignore, keep empty masks, sequence split) | Consistency across sources |
| D5 | 2026-12-20 | Time-of-day: day, night, dawn_dusk, unknown. Weather: clear, rain, snow, fog, overcast, unknown. Tags may overlap. Report sample counts | Lead decision |
| D6 | 2026-12-20 | Private repo, PR-only workflow after the initial commit | Lead decision |
| D7 | 2026-12-20 | 4 sprints. Feature freeze 14 Jan. Code freeze 18 Jan. Internal submission 19 Jan 17:00 | Lead decision |
| D8 | 2026-12-20 | Project field for the reviewer is named "Assigned Reviewer" | GitHub reserves the name "Reviewer"/"Reviewers" for its built-in PR field |
| D9 | 2026-12-20 | Branch protection/rulesets unavailable (private repo, free plan): the PR-only rule on `main` is enforced by convention and review | GitHub API returned 403 "Upgrade to GitHub Pro" |
| D10 | 2026-12-20 | Environments: Conda is the primary manager (`environment.yml`, Python 3.12, pins in `requirements.txt`); venv is the fallback without Conda. Mac = development, CPU/MPS; RTX 3090 (WSL2) = CUDA training and benchmarks, configured separately in S1-02 | Reproducible, isolated setup on two different machines |
| D11 | 2026-12-20 | BDD100K and CULane are already acquired in the shared Google Drive. Drive = raw read-only storage; each member copies only the subset they need; paths via `configs/local.yaml` | Datasets are too large for every laptop; avoids re-downloading |
| D12 | 2026-12-20 | Native YOLO26-Sem gives a class map only. `predict_proba` may return None; the pipeline `threshold` and the app's confidence control apply only when probabilities exist | Verified in the installed Ultralytics 8.4.250 semantic predictor |
| D13 | 2026-12-20 | `data.yaml` files omit `path:`, so Ultralytics resolves splits next to the YAML from any working folder | A relative `path:` resolved against Ultralytics' global datasets folder outside the repo root |
| D14 | 2026-12-26 | Main baseline model: U-Net with a ResNet-18 encoder (PyTorch + torchvision, ImageNet-pretrained encoder). YOLO26n-Sem is kept as the comparison model: same data, splits and metrics. Supersedes D2. The U-Net gives probabilities, so the pipeline threshold and the app's confidence control work with the main model (D12 now applies to YOLO26n-Sem only) | Lead decision (Rith) |
