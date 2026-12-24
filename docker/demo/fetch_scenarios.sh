#!/usr/bin/env bash
# CommonRoad XMLs and the authors' Frenetix logs of 100 scenarios, from the
# first author's public repository (MIT licence). Only *.xml and logs.csv.
set -euo pipefail
DEST="$1"
COMMIT=219957c
if [ ! -d "$DEST/.git" ]; then
  git clone --filter=blob:none --no-checkout \
    https://github.com/yuangao-tum/Riskaware-Scenario-analyse.git "$DEST"
fi
cd "$DEST"
git sparse-checkout set --no-cone \
  '/Scenarios/collision_scenarios/*.xml' \
  '/Scenarios/Simulation_scenarios_with_FrenetixMotionPlanner/*/logs.csv'
for _ in 1 2 3 4 5; do
  if git checkout -q "$COMMIT"; then break; fi
  sleep 5
done
find Scenarios -name logs.csv | wc -l
