"""Fill the authors' folder layout: XMLs, and planner logs for run "authors"."""
import os
import shutil
import sys

from common import LOGS, RISK, author_log, overlap, planner_subset, xml_path


def main():
    data, run = sys.argv[1:3]
    names = overlap(data) if run == "authors" else planner_subset(data)
    print(f"[prepare] {run}: {len(names)} scenarios")
    for folder in ("collision", "json_scenarios", "logs_new", "qwen_finetune_888",
                   "qwen_finetune_888_cleaned", "qwen_finetune_888_cleaned_splits"):
        shutil.rmtree(f"{RISK}/{folder}", ignore_errors=True)
        os.makedirs(f"{RISK}/{folder}")
    for name in names:
        shutil.copy(xml_path(data, name), f"{RISK}/collision/")
        if run == "authors":
            os.makedirs(f"{LOGS}/{name}")
            shutil.copy(author_log(data, name), f"{LOGS}/{name}/logs.csv")


if __name__ == "__main__":
    main()
