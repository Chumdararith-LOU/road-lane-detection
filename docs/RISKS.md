# Risk register

Reviewed at every Thursday/Friday meeting.

| # | Risk | Likelihood / impact | Fallback | Owner |
|---|---|---|---|---|
| R1 | YOLO26-Sem incompatible or blocked (version, CUDA, mask format) | Medium / High | Decide on U-Net + ResNet-18 as soon as the blocker is demonstrated (S1-02 milestones) | Rith |
| R2 | BDD lane labels missing from the downloaded archive, or CULane download too slow or large | Medium / High | Get the official BDD lane-label package. Use one CULane train driver folder and one test driver folder | Seyla |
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
