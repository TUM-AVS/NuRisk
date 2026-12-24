"""Stage 1: the public Frenetix planner with its default settings.

Only output options are set: PNG frames as in the authors' "gif" mode.
"""
import os
import sys
import time

from common import LOGS, RISK

FRENETIX = "/opt/frenetix"
OPTIONS = ["visualization.save_gif=True", "simulation.path_output=" + LOGS]


def main():
    os.chdir(FRENETIX)
    sys.path.insert(0, FRENETIX)
    sys.argv = ["main.py"] + OPTIONS  # read by OmegaConf.from_cli()
    from main import start_simulation

    # main.main() of the planner makes this file; the end status goes there
    scores = f"{FRENETIX}/logs/score_overview.csv"
    os.makedirs(os.path.dirname(scores), exist_ok=True)
    with open(scores, "w", encoding="utf-8") as f:
        f.write("scenario;agent;timestep;status;message\n")
    for xml in sorted(os.listdir(f"{RISK}/collision")):
        name = xml[:-4]
        start = time.time()
        start_simulation(name, f"{RISK}/collision", FRENETIX, LOGS, True)
        found = os.path.exists(f"{LOGS}/{name}/logs.csv")
        print(f"[stage 1] {name}: log={found}, {time.time() - start:.0f} s", flush=True)
    with open(scores, encoding="utf-8") as f:
        print(f.read())


if __name__ == "__main__":
    main()
