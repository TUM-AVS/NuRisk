"""Paths and small helpers shared by the demo scripts."""
import glob
import json
import os

import pandas as pd
import pyarrow.parquet as pq

RISK = "/home/yuan/Risk"
LOGS = f"{RISK}/logs_new"
REPO = f"{RISK}/Data_collection"


def scenario_ids():
    """{scenario: True if it is in the published dataset} from scenarios.txt."""
    ids = {}
    with open(f"{REPO}/scenarios.txt", encoding="utf-8") as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                ids[line.split()[0]] = line.rstrip().endswith("*")
    return ids


def xml_path(data, name):
    return f"{data}/riskaware/Scenarios/collision_scenarios/{name}.xml"


def author_log(data, name):
    return (f"{data}/riskaware/Scenarios/Simulation_scenarios_with_"
            f"FrenetixMotionPlanner/{name}/logs.csv")


def overlap(data):
    """Published scenarios for which XML and authors' planner log are public."""
    return sorted(s for s, used in scenario_ids().items() if used
                  and os.path.exists(xml_path(data, s))
                  and os.path.exists(author_log(data, s)))


def planner_subset(data):
    """The 10 scenarios of the stage-1 check (fixed before the first run)."""
    return overlap(data)[::7][:10]


def flatten(answers):
    """JSON answers -> table with the final-frame numbers."""
    rows = []
    for text in answers:
        a = json.loads(text)
        pos, risk = a["final_rel_position"], a["risk_assessment"]
        rows.append({
            "agent": a["agent_id"],
            "relative_direction": pos["relative_direction"],
            "adjusted_d_long": pos["distance_to_collision"].get("Longitudinal"),
            "adjusted_d_lat": pos["distance_to_collision"].get("Lateral"),
            "ttc_long": float(pos["time_to_collision"].get("Longitudinal", "nan")),
            "ttc_lat": float(pos["time_to_collision"].get("Lateral", "nan")),
            "v_long": a["velocity_last"].get("Longitudinal"),
            "v_lat": a["velocity_last"].get("Lateral"),
            "weight": risk["dominant_weight"],
            "risk": risk["overall_risk_score"],
            "n_frames": len(a["per_timestep_distances"]),
        })
    return pd.DataFrame(rows)


def published(data):
    frames = []
    for path in sorted(glob.glob(f"{data}/hf_text/*.parquet")):
        d = pq.read_table(path).to_pandas()
        d["split"] = os.path.basename(path).split("-")[0]
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["window"] = [i["path"].rsplit("_seq5_", 1)[1][:-4] for i in d.pop("image")]
    return pd.concat([d, flatten(d["answer"])], axis=1)
