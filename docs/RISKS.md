# Risk register

Reviewed at every Thursday/Friday meeting.

| # | Risk | Likelihood / impact | Fallback | Owner |
|---|---|---|---|---|
| R1 | U-Net baseline underperforms or trains too slowly on the RTX 3090 | Medium / High | Check at the S1-02 milestones; reduce epochs/batch; YOLO26n-Sem comparison results remain available | Rith |
| R2 | Datasets are acquired (Drive), but lane labels may be missing or incomplete, files may be corrupt, or Drive copying may be slow | Medium / High | Verify in S1-04 before converting. Get the official BDD lane-label package if needed. Copy only the selected subsets | Seyla |
| R3 | Sources define lanes differently | High / Medium | Report per source. Explain it in error analysis | Phayuk / Phak |
| R4 | A single RTX 3090 is the bottleneck | Medium / Medium | Overnight queue. Colab for prototypes. Fixed experiment list | Rith |
| R5 | Enhancement lowers accuracy | Medium / Low | Report it as a valid finding | Phayuk |
| R6 | Data leakage, or test set used too early | Low / High | Sequence-grouped split. No test evaluation before 15 Jan | Seyla / Phak |
| R7 | Lead overloaded | Medium / High | Reviews spread across members; ops tasks moved to Phak and Thorn | Rith |
| R8 | Branch protection unavailable on a private free-plan repo | Medium / Low | Enforce by convention plus Rith's review. GitHub Pro (Student Pack) enables protection | Rith |
| R9 | Demo fails on the presentation laptop or without internet | Low / High | Offline test from 15 Jan. Backup video | Thorn |
| R10 | Lecturer rejects a method | Low / Medium | Ask early in S1-03 and swap the method | Rith |
| R11 | Dataset licences broken by sharing | Low / High | No data in Git. Private team sharing only | Seyla |
| R12 | Ultralytics is AGPL-3.0 | Low / Low | Fine for a private academic project. Note it in the README | Rith |
| R13 | Too few samples in some condition groups | High / Medium | Show n per group and flag low_n results | Phak |
| R14 | Mac and RTX 3090 environments drift apart (CUDA build, versions) | Medium / Medium | Same pins in `requirements.txt`; record machine-specific facts in MODEL.md; rerun tests on both | Rith |
| R15 | Rith's Mac uses the shared Conda env `deepseek`, which other projects also use | Medium / Low | Rith keeps a local package backup of that env; members use the dedicated `environment.yml` env | Rith |
| R16 | No probabilities from native YOLO26-Sem (no confidence threshold) | Confirmed / Low | Affects the comparison model only (D14); hide the threshold control when it is loaded | Rith / Thorn |
| R17 | Two models to set up and train increase Rith's workload | Medium / Medium | U-Net first; YOLO26n-Sem limited to one comparison configuration; Phak prepares configs | Rith |
