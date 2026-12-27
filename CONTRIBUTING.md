# Contributing

## Workflow (every card)
1. Pick your assigned card on the GitHub Project board.
2. Move it to **In Progress**.
3. Create a feature branch: `git switch -c feat/<card-id>-<short-name>` (e.g. `feat/S1-08-metrics`).
4. Implement the work.
5. Run `pytest` locally.
6. Open a pull request titled `[<card-id>] <card title>` using the PR template.
7. Move the card to **In Review**.
8. Address the reviewer's feedback (reviewer = the card's "Assigned Reviewer" field).
9. Merge after approval (squash merge). Rith approves integration.
10. Verify the integration on `main`.
11. Move the card to **Done**.

Statuses: Backlog · Ready · In Progress · In Review · Blocked · Done. Use **Blocked** with a comment saying what you need.

**No direct pushes to `main`. No force-push.**

## Coding standards
- Python 3.12 (3.11 minimum), PEP 8. Set up the environment as in the README (Conda `environment.yml`, or a venv without Conda).
- Type hints and docstrings on every interface function in `docs/INTERFACES.md`.
- No absolute paths in code; read them from `configs/local.yaml` (copy `configs/local.example.yaml`).
- Never commit data, masks, weights, `.env` or `configs/local.yaml`.
- Changing a contract: comment on the affected card, get Rith's approval, add a row to `docs/DECISIONS.md`.
- Keep notebooks for exploration in `notebooks/<nickname>_*.ipynb`; reusable code goes in `src/`.

## Weekly report
Every Wednesday by 21:00: `docs/reports/W<n>_<nickname>.md` using `docs/reports/TEMPLATE.md`.
