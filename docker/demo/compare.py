"""Compare the published dataset, the paper (Fig. 3b) and our two runs."""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from common import REPO, author_log, flatten, overlap, planner_subset, published

sys.path.insert(0, f"{REPO}/Riskscore_calculation")
import risk_score_calculator_multi_enhanced as scorer  # noqa: E402

# Paper, Fig. 3b, orange bars: CommonRoad VQA samples with risk score 0..5
FIG3B = [953, 1433, 6993, 6156, 27872, 20338]
KEY = ["scenario", "window", "agent"]


def verdict(name, ok, text):
    print(f"[demo] {name}: {'PASS' if ok else 'FAIL'}  {text}")
    return ok


def check_data(pub):
    counts = [int((pub.risk == k).sum()) for k in range(6)]
    split = pub.split.value_counts().to_dict()
    print("[C1] risk score    0..5 published:", counts, " paper Fig. 3b:", FIG3B)
    ok = (len(pub) == 63745 and split == {"train": 57370, "validation": 6375}
          and pub.scenario.nunique() == 888
          and all(abs(c - f) <= 0.05 * f for c, f in zip(counts, FIG3B)))
    return verdict("C1 data = paper", ok, f"rows {len(pub)} {split}, "
                   f"scenarios {pub.scenario.nunique()}")


def check_scorer(pub, out):
    usable = pub.dropna(subset=["adjusted_d_long", "adjusted_d_lat"]).copy()
    scored = scorer.calculate_risk_scores_enhanced(usable)
    same = scored.risk_score == scored.risk
    rate = same.sum() / len(pub)
    table = scored.assign(same=same).groupby("relative_direction").agg(
        rows=("same", "size"), same=("same", "mean"),
        published_weight=("weight", "mean"), code_weight=("wdominant", "mean"))
    print("[C2] by direction:\n" + table.round(4).to_string())
    scored[~same].drop(columns=["answer", "question"]).to_csv(
        f"{out}/c2_differences.csv", index=False)
    return verdict("C2 scorer", rate >= 0.99, f"{same.sum()} of {len(pub)} rows "
                   f"have the published risk score ({100 * rate:.2f} %)")


def our_rows(out, run):
    entries = []
    for part in ("train", "eval"):
        with open(f"{out}/{run}/{part}.json", encoding="utf-8") as f:
            entries += json.load(f)
    d = pd.DataFrame({
        "scenario": [e["scenario"] for e in entries],
        "window": [e["image"].rsplit("_seq5_", 1)[1][:-4] for e in entries]})
    return pd.concat([d, flatten(e["conversations"][1]["value"] for e in entries)], axis=1)


def match(pub, ours, names, label, out):
    ref = pub[pub.scenario.isin(names)]
    both = ref.merge(ours, on=KEY, suffixes=("_pub", "_our"))
    same = both.risk_pub == both.risk_our
    cover = len(both) / len(ref)
    print(f"[{label}] published rows {len(ref)}, our rows {len(ours)}, "
          f"in both {len(both)} ({100 * cover:.2f} %)")
    if both.empty:
        return cover, 0.0
    for col in ("adjusted_d_long", "adjusted_d_lat", "v_long", "v_lat"):
        diff = (both[f"{col}_our"] - both[f"{col}_pub"]).abs()
        print(f"[{label}]   |{col}| difference: median {diff.median():.3f}, "
              f"90 % {diff.quantile(0.9):.3f}, <= 0.011: {100 * (diff <= 0.011).mean():.1f} %")
    kappa = cohen_kappa_score(both.risk_pub, both.risk_our, weights="quadratic")
    direction = (both.relative_direction_pub == both.relative_direction_our).mean()
    print(f"[{label}]   same direction {100 * direction:.2f} %, same risk score "
          f"{same.sum()} of {len(both)} ({100 * same.mean():.2f} %), MAE "
          f"{(both.risk_pub - both.risk_our).abs().mean():.3f}, QWK {kappa:.3f}")
    print(pd.crosstab(both.risk_pub, both.risk_our).to_string())
    both.drop(columns=["answer", "question"]).to_csv(f"{out}/match_{label}.csv", index=False)
    return cover, same.mean()


def check_planner(data, out):
    good = 0
    names = planner_subset(data)
    cols = ["x_position_vehicle_m", "y_position_vehicle_m"]
    for name in names:
        path = f"{out}/planner/scenarios/{name}/logs.csv"
        if not os.path.exists(path):
            print(f"[C4] {name}: no log")
            continue
        ours = pd.read_csv(path, sep=";").set_index("trajectory_number")[cols]
        ref = pd.read_csv(author_log(data, name), sep=";").set_index("trajectory_number")[cols]
        both = ref.join(ours, rsuffix="_our", how="inner")
        err = np.hypot(both.iloc[:, 0] - both.iloc[:, 2], both.iloc[:, 1] - both.iloc[:, 3])
        good += err.mean() < 0.5
        print(f"[C4] {name}: steps authors {len(ref)}, ours {len(ours)}; ego position "
              f"error mean {err.mean():.3f} m, max {err.max():.3f} m")
    return verdict("C4 planner", good >= 7, f"{good} of {len(names)} scenarios with mean error < 0.5 m")


def main():
    data, out = sys.argv[1:3]
    pub = published(data)
    results = [check_data(pub), check_scorer(pub, out)]
    names = overlap(data)
    cover, same = match(pub, our_rows(out, "authors"), names, "C3", out)
    results.append(verdict("C3 stages 2-5", cover >= 0.9 and same >= 0.9,
                           f"{len(names)} scenarios: {100 * cover:.2f} % of the published rows "
                           f"regenerated, {100 * same:.2f} % with the same risk score"))
    results.append(check_planner(data, out))
    match(pub, our_rows(out, "planner"), planner_subset(data), "stages 1-5", out)
    print(f"[demo] RESULT: {'PASS' if all(results) else 'FAIL'}")


if __name__ == "__main__":
    main()
