#!/usr/bin/env bash
# Start the visual lab. Clearing PYTHONPATH stops ROS packages from breaking the environment.
# The ( ) keeps everything separate from your terminal, so ". tools/lab.sh" is safe too.
(
  cd "$(dirname "${BASH_SOURCE[0]}")/.." &&
  env -u PYTHONPATH .venv/bin/python -m streamlit run tools/lab.py \
    --server.address localhost --browser.gatherUsageStats false "$@"
)
