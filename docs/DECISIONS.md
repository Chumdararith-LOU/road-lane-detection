# Decision log

Add a row for every decision that affects more than one member.

| ID | Date | Decision | Reason |
|---|---|---|---|
| D1 | 2026-12-20 | Topic: lane detection only (binary semantic segmentation) | Matches course Project 2 |
| D2 | 2026-12-20 | Primary model: native Ultralytics YOLO26n-Sem. Fallback: U-Net + ResNet-18. Canny + Hough is optional | Lead decision. Early validation is in S1-02 |
| D3 | 2026-12-20 | Data: BDD100K + CULane subset. Cityscapes for qualitative demos only | Cityscapes has no lane labels |
| D4 | 2026-12-20 | Data policy per DATA_POLICY.md (letterbox, 5 px, 255 ignore, keep empty masks, sequence split) | Consistency across sources |
| D5 | 2026-12-20 | Time-of-day: day, night, dawn_dusk, unknown. Weather: clear, rain, snow, fog, overcast, unknown. Tags may overlap. Report sample counts | Lead decision |
| D6 | 2026-12-20 | Private repo, PR-only workflow after the initial commit | Lead decision |
| D7 | 2026-12-20 | 4 sprints. Feature freeze 14 Jan. Code freeze 18 Jan. Internal submission 19 Jan 17:00 | Lead decision |
| D8 | 2026-12-20 | Project field for the reviewer is named "Assigned Reviewer" | GitHub reserves the name "Reviewer"/"Reviewers" for its built-in PR field |
| D9 | 2026-12-20 | Branch protection/rulesets unavailable (private repo, free plan): the PR-only rule on `main` is enforced by convention and review | GitHub API returned 403 "Upgrade to GitHub Pro" |
