#!/usr/bin/env bash
# Entry point of docker/Dockerfile.demo: "fetch", "demo", or any command.
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-demo}" in
  fetch)
    bash fetch_scenarios.sh /data/riskaware
    python fetch_hf_text.py /data/hf_text
    ;;
  demo)
    export OUT="${OUT:-/data/out}"
    mkdir -p "$OUT"
    # A: stages 2-5 from the authors' planner logs (all scenarios of both sets)
    python prepare_inputs.py /data authors "$OUT"
    bash run_stages.sh authors "$OUT"
    # B: stage 1 with the Frenetix planner on 10 scenarios, then stages 2-5
    python prepare_inputs.py /data planner "$OUT"
    python run_frenetix.py "$OUT"
    bash run_stages.sh planner "$OUT"
    python compare.py /data "$OUT"
    ;;
  *) exec "$@" ;;
esac
