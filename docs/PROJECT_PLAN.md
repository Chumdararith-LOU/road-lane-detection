# Project Plan — Road Lane Detection under Varying Conditions (v2)

Approved 2026-12-20. Live progress lives in the GitHub Project "Road Lane Detection". Meeting times/locations are managed manually by Rith (meetings generally on Thursdays or Fridays).

## 1. Overview

- **Topic:** Road Lane Detection under Varying Conditions (course Project 2). The task is binary semantic segmentation of lane markings in road images under different time-of-day and weather conditions.
- **Course:** Integrated AI & Image Processing project. The brief requires five things:
  1. A dataset combined from multiple sources.
  2. Data cleansing including image quality enhancement.
  3. A trained and explained AI model.
  4. A Streamlit deployment.
  5. Submission of slides, source code and app, **without the dataset**.

  Presentations are on 25 and 27 Jan 2027: 10 min plus 10 min Q&A.
- **Primary model:** official Ultralytics **YOLO26n-Sem** (`yolo26n-sem.pt`, task `semantic`). Docs: https://docs.ultralytics.com/tasks/semantic/ and https://docs.ultralytics.com/datasets/semantic/. Its real architecture, activation, loss and output format must be inspected and documented in card S1-02. Do not assume anything about them.
- **Fallback model:** U-Net with a ResNet-18 encoder. It is used only if YOLO26-Sem hits a demonstrated blocker, and the decision is made early in S1.
- **Optional classical baseline:** Canny + Hough Transform. A second deep-learning architecture is not mandatory.
- **Data sources:**
  - BDD100K lane labels and CULane (subset) are the primary sources.
  - Cityscapes demoVideo and foggyDBF have no lane labels. They are used only for qualitative unseen-domain demos.
- **Training:** prototypes run on Colab or CPU with small subsets. All full runs happen on Rith's RTX 3090 24 GB (WSL2).
- **Out of scope:**
  - Video processing.
  - Lane instance tracking.
  - Lane type classes.
  - Cloud deployment.
  - New features after the 14 Jan feature freeze.

## 2. Requirement coverage

Lesson refs:
- **Intro** = Introduction to AI
- **L3** = Machine Learning Overview
- **L4** = Machine Learning Process (Cont)
- **L5** = Linear Regression

A ⚠ means no supplied lesson covers the item yet. Image Processing slides are pending, and S1-03 confirms these items with the lecturer without blocking work.

| ID | Requirement | Lesson ref | Cards |
|---|---|---|---|
| A1 | Multi-source dataset integration | L4 p2; Intro p29 | S1-04, S1-05, S2-02 |
| A2 | Cleaning + annotation standardisation | L4 p2; L4 p12 (missing-data flags) | S1-06, S2-02, S2-04 |
| A3 | Image quality enhancement (CLAHE, gamma, noise reduction, filters, histograms) | ⚠ IP slides | S1-07, S2-04, S3-04 |
| A4 | CNN lane segmentation (encoder/decoder, convolution, pooling, skip connections, upsampling, output activation) | Intro p9, p23 ⚠ | S1-02, S2-01 |
| A5 | Feature extraction | L4 p7, p9 | S1-02, S4-01 |
| A6 | Activation and loss functions (as actually implemented by YOLO26-Sem) | L5 p8 (cost function) ⚠ | S1-02, S4-01 |
| A7 | Backpropagation and optimisation | L5 p9–16, p11, p18–19 | S2-01, S4-01 |
| A8 | Input normalisation | L4 p10 | S1-02 |
| A9 | Hyperparameter experiments | L5 p20–23 | S3-01, S3-06 |
| A10 | Training/validation loss monitoring | L5 p12–16 | S2-01, S2-05 |
| A11 | Final test evaluation (lane IoU, Dice/F1, precision, recall, latency) | L3 p5 ⚠ | S4-05 |
| A12 | Error analysis (validation during development) | ⚠ | S3-06 |
| A13 | Varying conditions (time-of-day, weather, source) with sample counts | Brief §3 | S2-02, S2-05, S4-05 |
| A14 | Streamlit deployment (10 features, offline) | Brief §1 ⚠ | S1-10, S2-06, S3-07, S4-07 |
| A15 | Canny + Hough baseline (optional) | ⚠ IP slides | S3-05 |
| A16 | Submission without dataset | Brief §2 | S4-02 |

## 3. Sprints and internal deadlines

| Sprint | Dates | Goal | Internal deadline |
|---|---|---|---|
| S1 | Mon 21 Dec – Thu 31 Dec 2026 | Each module works on its own using synthetic, sample or mock data. YOLO26-Sem validated early. Real data converted | 31 Dec: core modules work individually |
| S2 | Fri 1 Jan – Thu 7 Jan 2027 | Real data runs through the whole chain. First full baseline trained and evaluated on **validation** | 7 Jan: first trained baseline |
| S3 | Fri 8 Jan – Thu 14 Jan | Experiments, enhancement study, integrated app | 14 Jan: feature freeze + integrated app |
| S4 | Fri 15 Jan – Wed 20 Jan | Freeze, one final test evaluation, slides, release, submission. **No new models or features.** | 17 Jan: final experiments and evaluation done. 18 Jan: code freeze and release candidate. 19 Jan 17:00: internal submission. 20 Jan: emergency buffer only |

S1-02 milestones (early technical validation):

| Date | Milestone |
|---|---|
| 23 Dec | Environment and pretrained inference verified |
| 25 Dec | Synthetic training verified |
| 28 Dec | Small real-data training verified (if data access allows) |
| 31 Dec | Complete training pipeline operational |

If YOLO26-Sem hits a major blocker, decide on the fallback immediately. Do not wait for 31 Dec.

## 4. Meetings

Common to all meetings:
- Time is **TBD** (Rith will fill it in), except 19 Jan. Location is **TBD**. Timezone is Asia/Phnom_Penh.
- Weekly progress reports are due **every Wednesday at 21:00** before the Thursday meeting, in `docs/reports/`.
- Every meeting covers, in order:
  1. Individual progress updates.
  2. Demonstrations of completed work.
  3. Technical blockers and dependencies.
  4. Architecture and integration review.
  5. Next tasks and commitments.
- Extra meetings are held only for integration problems, critical blockers or rehearsal.

| Date | Meeting | Duration | Focus | Expected outcome |
|---|---|---|---|---|
| Mon 21 Dec 2026 | Project kickoff | 60 min | Walk through plan and contracts, demo the Git workflow, data access, each member picks their first card | All S1 cards Ready or In Progress. Everyone has cloned the repo and run `pytest` |
| Thu 24 Dec 2026 | Initial progress review | 45 min | YOLO26-Sem environment and pretrained inference (23 Dec milestone); dataset audit; first enhancement images; app shell | Subset sizes approved. Pilot data plan confirmed |
| Thu 31 Dec 2026 | Sprint 1 review | 60 min | Every module demoed on its own. Training pipeline operational. Lecturer answers (S1-03) | 31 Dec deadline met, or a recovery plan. S2 cards Ready |
| Thu 7 Jan 2027 | Sprint 2 review | 60 min | Baseline loss curves; validation metrics with sample counts; enhancement in the app; pipeline with the real model | Baseline accepted. Experiment plan agreed |
| Thu 14 Jan 2027 | Sprint 3 review + feature freeze | 60 min | Integrated app; experiment table; enhancement comparison; validation error gallery | Feature freeze declared. Final configuration chosen on validation |
| Mon 18 Jan 2027 | Integration & submission review | 45 min | Release candidate from a fresh clone; final test tables; merged slides; packaging check | RC approved, or a fixes-only list |
| Tue 19 Jan 2027 | Final submission verification | 30 min, **16:00–16:30** | Run the submission checklist, then submit before 17:00 | Internal submission done. 20 Jan kept as buffer |
| Sun 24 Jan 2027 | Presentation rehearsal | 60 min | Two full 10-min runs + mock Q&A, one question per member | Timing fits. Backup demo video ready |

## 5. Workload (≈10 h/week each; estimates, not limits)

| Member | Card hours | Meetings | Other | Total |
|---|---|---|---|---|
| Rith | 31 | 6 | 6 (PR reviews, supervision) | **43** |
| Seyla | 36 | 6 | — | **42** |
| Phayuk | 34 | 6 | — | **40** |
| Phak | 36 | 6 | — | **42** |
| Thorn | 34 | 6 | — | **40** |

About 4 h of operational work moved from Rith to two members:
- To Phak: experiment configuration preparation, tracking and logging (in S2-05 and S3-06).
- To Thorn: release packaging verification and offline application testing (in S4-07).

Rith keeps:
- System architecture and model architecture.
- Training supervision and GPU management.
- Technical decisions and integration approval.
- Developer supervision and PR reviews.
- Final QA, release approval and submission.

## 6. Presentation allocation (10 min)

| Slot | Section | Speaker | Time (min) |
|---|---|---|---|
| 1 | Problem and system overview | Rith | 1.0 |
| 2 | Dataset: sources, merging, cleaning, distribution | Seyla | 1.5 |
| 3 | Image enhancement and histograms | Phayuk | 1.5 |
| 4 | How the model works | Rith | 1.5 |
| 5 | Training, hyperparameters, loss curves | Rith | 1.0 |
| 6 | Evaluation and error analysis | Phak | 1.5 |
| 7 | Live Streamlit demo on unseen images | Thorn | 2.0 |

In Q&A, each member answers for their own modules.


## Model training strategy
- Primary: official Ultralytics YOLO26n-Sem (`yolo26n-sem.pt`, task `semantic`), fine-tuned on our binary lane masks (0 background, 1 lane, 255 ignore).
- Early validation milestones in S1-02 (23/25/28/31 Dec). The real architecture, activation, loss and output are documented in docs/MODEL.md after inspection — not assumed.
- Start with one simple reproducible baseline (S2-01), then 4–6 planned hyperparameter runs (S3-01) chosen on validation only.
- Prototypes on Colab/CPU with small subsets; full runs only on Rith's RTX 3090 (WSL2). Configs in `configs/`, run folders in `results/runs/`, weights in `models/` (not in Git).
- Fallback: U-Net with ResNet-18 encoder, only after a demonstrated blocker. Optional classical baseline: Canny + Hough. A second deep model is not mandatory.

## Evaluation strategy
- Primary metric: lane-class IoU; also Dice/F1, precision, recall (micro-averaged from summed TP/FP/FN, ignore = 255), inference latency (mean, p95), training/validation loss curves.
- Report by data source, time of day (day, night, dawn_dusk, unknown) and weather (clear, rain, snow, fog, overcast, unknown); groups may overlap. Always show sample counts; groups with n < 50 are indicative only.
- Validation: model selection, tuning, enhancement comparison, development error analysis. Test: used once in S4-05 on the frozen model.
- Enhancement comparison: the same trained model on original, CLAHE, gamma-corrected and combined images — IoU, F1 and latency. Enhancement is not assumed to help.

## Git development workflow
See CONTRIBUTING.md (card → In Progress → branch → test → PR → In Review → review → merge → verify → Done). No direct pushes to `main`.

## Submission checklist (internal deadline 19 Jan 2027 17:00)
- [ ] Slides PDF covering the 5 brief sections in `docs/slides/`
- [ ] Code at the final tag; README run steps tested from a fresh clone
- [ ] Streamlit app runs offline; weights available as a private Release asset or as the lecturer instructs
- [ ] No dataset images/masks, checkpoints, `.env` or `configs/local.yaml` in the package
- [ ] docs/SOURCES.md cites every dataset with licence
- [ ] Final test tables match the release weights
- [ ] No unresolved `TODO` in submitted code
- [ ] Submitter: Rith. Destination and official submission time: TBD (confirm with lecturer)
