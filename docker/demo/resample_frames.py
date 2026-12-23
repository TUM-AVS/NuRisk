"""Frames at 2 Hz in <scenario>/plots_resampled (this step is not in the repo).

Rule read from the window names of the published dataset: every 5th time step,
counted back from the last one. Planner PNGs are used when they exist; else a
simple BEV is drawn from the CSV files of stage 2 (images are not compared).
"""
import json
import os
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.transforms import Affine2D

from common import LOGS, RISK

EGO = (4.508, 1.610)


def bounds(name):
    with open(f"{RISK}/json_scenarios/{name}.json", encoding="utf-8") as f:
        lanelets = json.load(f)["lanelet"]
    for lanelet in lanelets if isinstance(lanelets, list) else [lanelets]:
        for side in ("leftBound", "rightBound"):
            yield np.array([[float(p["x"]["text"]), float(p["y"]["text"])]
                            for p in lanelet[side]["point"]])


def box(ax, row, color):
    turn = Affine2D().rotate(row.orientation).translate(row.x_position, row.y_position)
    ax.add_patch(Rectangle((-EGO[0] / 2, -EGO[1] / 2), *EGO, color=color,
                           transform=turn + ax.transData))


def draw(target, lines, ego, others):
    fig = plt.figure(figsize=(4, 4), dpi=70)
    ax = fig.add_axes([0, 0, 1, 1])
    for line in lines:
        ax.plot(line[:, 0], line[:, 1], color="0.6", lw=0.6)
    for row in others.itertuples():
        box(ax, row, "tab:orange")
        ax.text(row.x_position, row.y_position, str(row.obstacle_id), fontsize=6,
                clip_on=True)
    box(ax, ego, "tab:blue")
    ax.set_xlim(ego.x_position - 30, ego.x_position + 30)
    ax.set_ylim(ego.y_position - 30, ego.y_position + 30)
    ax.axis("off")
    fig.savefig(target)
    plt.close(fig)


def main():
    total = 0
    for name in sorted(os.listdir(LOGS)):
        folder = f"{LOGS}/{name}"
        if not os.path.exists(f"{folder}/ego_trajectory.csv"):
            continue
        ego = pd.read_csv(f"{folder}/ego_trajectory.csv")
        others = pd.read_csv(f"{folder}/dynamic_obstacles.csv")
        lines = list(bounds(name))
        os.makedirs(f"{folder}/plots", exist_ok=True)
        os.makedirs(f"{folder}/plots_resampled", exist_ok=True)
        last = int(ego.timestep.max())
        for t in range(last % 5, last + 1, 5):
            target = f"{folder}/plots_resampled/{name}_{t}.png"
            source = f"{folder}/plots/{name}_{t}.png"
            if os.path.exists(source):
                shutil.copy(source, target)
            else:
                draw(target, lines, next(ego[ego.timestep == t].itertuples()),
                     others[others.timestep == t])
            total += 1
    print(f"[resample] {total} frames")


if __name__ == "__main__":
    main()
