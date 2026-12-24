---
venue: ICRA
year: 2026
repo: TUM-AVS__NuRisk
url: https://github.com/TUM-AVS/NuRisk
commit: efb6f90
paper: "NuRisk: A Visual Question Answering Dataset for Agent-Level Risk Assessment in Autonomous Driving"
languages: Python
ros: none
upstream_docker: "Dockerfile not tried (CUDA image for stage 6, fine-tuning, which is out of scope)"
replication_files: docker/Dockerfile.demo, docker/demo/ (entrypoint.sh, fetch_scenarios.sh, fetch_hf_text.py, common.py, prepare_inputs.py, run_frenetix.py, resample_frames.py, run_stages.sh, compare.py)
base_image: python:3.11-slim-bookworm
gpu_required: "no (stages 1-5); yes for stage 6 (fine-tuning, not run)"
data: "downloaded: text columns of all 67 shards of Yuan-avs/Nurisk (Hugging Face), CommonRoad XMLs and authors' planner logs from yuangao-tum/Riskaware-Scenario-analyse (206 MB)"
demo: "stages 1-5 of the pipeline (Frenetix planner, trajectories, safety metrics, risk scores, VQA rows), compared row by row with the published dataset and with Fig. 3b"
run_command: "docker build -f docker/Dockerfile.demo -t osrr/tum-avs__nurisk:demo . && docker run --rm -v <data>:/data osrr/tum-avs__nurisk:demo fetch && docker run --rm -v <data>:/data osrr/tum-avs__nurisk:demo"
result: partial
result_detail: "All 4 checks pass: published score counts equal Fig. 3b exactly; repo scorer equals the published risk score in 63,745 of 63,745 rows; stages 2-5 on 72 scenarios regenerate 93.19 % of the rows, 99.10 % with the same score; Frenetix gives the authors' ego path within 3 mm in 9 of 10 scenarios. VLM experiments (Tables I, II, Fig. 5) not run: no public checkpoint, paid models"
fixes: "wrote the missing 2 Hz frame step (plots_resampled); image with a /home/yuan/Risk layout for the fixed paths; ran filter_close_obstacles_multi.py, csv_to_json_enhanced.py and stage 2, which run_pipeline.py leaves out; build-essential for polygon3; wale-net and CPU torch for the planner; created logs/score_overview.csv for the planner"
image_size: 2.66 GB
build_minutes: 4
work_minutes: 110
date: "2026-12-23"
---

## Summary

NuRisk turns driving scenarios into questions and answers about the risk of each agent near the ego car (0 collision ... 5 negligible). The repository has the pipeline for the CommonRoad part of the dataset (stages 1-5) and a launcher for fine-tuning (stage 6).

Stages 1-5 reproduce the published dataset very well. The published dataset has exactly the counts of Fig. 3b of the paper. The scorer of the repository gives the published risk score in all 63,745 rows. On the 72 scenarios with public inputs, 99.10 % of the regenerated rows have the published risk score. The Frenetix planner gives the authors' ego trajectory, within 3 mm, in 9 of 10 scenarios.

All four checks passed. The result is `partial` because the VLM experiments (Tables I and II, Fig. 5) were not run: the fine-tuned model is not public, the best models are paid APIs, and there is no evaluation code in the repository. The nuScenes and Waymo parts (1.1M of the samples) have no code either.

One finding matters for users of the labels: agents straight behind the ego car seem to get the wrong weight, which would change 6,748 labels (see Notes).

## Repository

- Python scripts in five folders, no package, no ROS. Paths are fixed in each script (`/home/yuan/Risk/...`).
- Stage 1 is the external Frenetix-Motion-Planner (public, LGPL-3.0). `scenarios.txt` lists 1083 scenarios, 888 of them in the published dataset.
- One issue (closed): a request to publish the fine-tuned 7B model. No model was found under the author's Hugging Face account. One branch.
- Dataset: 126 GB of parquet on Hugging Face, no login. Only the text columns were read (HTTP range requests), plus one image.

## Steps

1. Read the paper, code and issue. The CommonRoad GitLab repository asks for a login now, and the XMLs named in the README are not in the NuRisk repository. The first author's earlier public repository (`Riskaware-Scenario-analyse`, MIT, commit 219957c) has XMLs and Frenetix `logs.csv` files for 100 scenarios; 87 are in `scenarios.txt` and 72 in the published 888.
2. Pass criterion, written before the first run of any code:
   - C1: 63,745 published rows (57,370 / 6,375), 888 scenarios, each count of Fig. 3b within 5 %.
   - C2: the repository's scorer, applied to the published direction, distances and TTC, gives the published risk score in at least 99 % of all rows.
   - C3: stages 2-5 from the authors' logs, 72 scenarios: at least 90 % of the published rows regenerated, at least 90 % of these with the same risk score.
   - C4: Frenetix with default settings on 10 scenarios (every 7th of the 72): mean ego position error below 0.5 m in at least 7.
3. First build failed: `polygon3` has no wheel. Fix: `build-essential`.
4. First run: stages 2-5 worked; the planner stopped with `ModuleNotFoundError: No module named 'prediction'`. This module comes with `wale-net`. Fix: `wale-net==3.0.3` and CPU torch 2.2.2.
5. The step that writes `plots_resampled/` (2 Hz frames) is not in the repository. The window names of the published images show the rule: every 5th time step, counted back from the last one. `resample_frames.py` does this. For check C3 there are no planner images, so it draws simple stand-in BEV images; images are not part of any check.
6. `run_pipeline.py` leaves out stage 2, `filter_close_obstacles_multi.py` and `csv_to_json_enhanced.py`; `docker/demo/run_stages.sh` runs all scripts in the order that their inputs need. No upstream file is changed.
7. Second run: all checks passed. The planner reported a missing `logs/score_overview.csv` after each finished log; `main.py` of the planner normally creates it. Fixed, and the whole demo was run again (third run).

All containers ran with `--cpus=2`, without GPU, on a shared computer.

## Result

Third run. The second run gave the same numbers, and the same planner trajectories in all 10 scenarios.

```
[C1] risk score    0..5 published: [953, 1433, 6993, 6156, 27872, 20338]  paper Fig. 3b: [953, 1433, 6993, 6156, 27872, 20338]
[demo] C1 data = paper: PASS  rows 63745 {'train': 57370, 'validation': 6375}, scenarios 888
[demo] C2 scorer: PASS  63745 of 63745 rows have the published risk score (100.00 %)
[C3] published rows 4038, our rows 4051, in both 3763 (93.19 %)
[C3]   same direction 99.50 %, same risk score 3729 of 3763 (99.10 %), MAE 0.012, QWK 0.994
[demo] C3 stages 2-5: PASS  72 scenarios: 93.19 % of the published rows regenerated, 99.10 % with the same risk score
[C4] ARG_Carcarana-1_8_T-1: steps authors 32, ours 32; ego position error mean 0.000 m, max 0.000 m
[C4] DEU_Aschaffenburg-15_26_T-1: steps authors 71, ours 71; ego position error mean 0.000 m, max 0.000 m
[C4] DEU_Bremen-33_33_T-1: steps authors 54, ours 54; ego position error mean 0.000 m, max 0.003 m
[C4] DEU_Leipzig-13_19_T-1: steps authors 43, ours 43; ego position error mean 0.000 m, max 0.000 m
[C4] DEU_Nuremberg-24_13_T-1: steps authors 85, ours 85; ego position error mean 0.000 m, max 0.000 m
[C4] DEU_Salzwedel-80_1_T-2: steps authors 132, ours 117; ego position error mean 1.956 m, max 8.914 m
[C4] DEU_Weimar-57_1_T-1: steps authors 93, ours 93; ego position error mean 0.000 m, max 0.000 m
[C4] ESP_Barcelona-49_21_T-1: steps authors 44, ours 44; ego position error mean 0.000 m, max 0.000 m
[C4] ESP_Vigo-99_28_T-1: steps authors 47, ours 47; ego position error mean 0.000 m, max 0.000 m
[C4] GRC_NeaSmyrni-98_1_T-1: steps authors 48, ours 48; ego position error mean 0.000 m, max 0.000 m
[demo] C4 planner: PASS  9 of 10 scenarios with mean error < 0.5 m
[stages 1-5] published rows 632, our rows 639, in both 517 (81.80 %)
[stages 1-5]   same direction 97.68 %, same risk score 497 of 517 (96.13 %), MAE 0.046, QWK 0.980
[demo] RESULT: PASS
```

| Quantity | Paper / published | Ours |
|---|---|---|
| CommonRoad samples with score 0, 1, 2, 3, 4, 5 (Fig. 3b) | 953, 1433, 6993, 6156, 27872, 20338 | same, counted in the published dataset |
| Published risk score from the repository's scorer | 63,745 rows | 63,745 equal (100 %) |
| Rows of 72 scenarios, stages 2-5 | 4,038 | 3,763 regenerated (93.19 %), 3,729 with the same score (99.10 %), QWK 0.994 |
| Rows of 10 scenarios, stages 1-5 with our own planner run (no criterion) | 632 | 517 regenerated (81.80 %), 497 with the same score (96.13 %), QWK 0.980 |
| Ego path of the planner, 10 scenarios | authors' logs | 9 within 3 mm; DEU_Salzwedel-80_1_T-2 mean error 1.96 m (117 steps, authors 132) |
| End of the 10 planner runs | collision set | all 10 end in a collision |

The 275 rows that were not regenerated are all from three scenarios (USA_Washington-34_15_T-1, DEU_Salzwedel-80_1_T-2, FRA_Dijon-24_4_T-1). There the frame times of the dataset do not fit the length of the public logs, so the dataset comes from another planner run. In DEU_Salzwedel-80_1_T-2 our own planner run also differs from the authors' log.

One published image (DEU_Bremen-33_33_T-1, steps 8-28) was compared by eye with our planner frames: same map, same vehicles and IDs, same positions. The authors' image has a blue ego car and no traffic lights or planned trajectories, so other drawing settings were used.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/TUM-AVS__NuRisk.git
cd TUM-AVS__NuRisk
docker build -f docker/Dockerfile.demo -t osrr/tum-avs__nurisk:demo .
mkdir -m 777 <data>
docker run --rm -v <data>:/data osrr/tum-avs__nurisk:demo fetch   # once, about 30 minutes
docker run --rm -v <data>:/data osrr/tum-avs__nurisk:demo         # about 25 minutes with 2 CPUs
```

Results are in `<data>/out`.

## Limitations / notes

- Not run: stage 6 (training), Tables I and II and Fig. 5 (VLMs), upload to Hugging Face, the nuScenes and Waymo parts (no code), and the 816 published scenarios whose planner logs are not public.
- **Weight of agents straight behind the ego car.** `safety_multi.py` (line 55) names this direction `Behind`, but the scorer (`risk_score_calculator_multi_enhanced.py`, line 17) gives weight 1.0 only to `front` and `rear`. Its docstring says "Front/Back: wdominant = 1". So `Behind` gets 0.5, and because the lateral distance and lateral TTC scores are 0 there, the risk score can never be above 2 ("High Risk"), also for a car far behind that moves away. The published labels have this too: 7,004 `Behind` rows, all with weight 0.5. With weight 1.0, 6,748 of them (10.6 % of the dataset) would change; 5,403 of the 6,993 rows with score 2 would become 4 or 5. This does not look intended:
  - Fig. 2 of the paper has a "Weights Map" with 1 in the cells in front of and behind the ego car, and 0.5 only in the four corners. The text of the paper does not give the weights.
  - The prompt in the group's earlier repository (`TUM-AVS/From-Words-to-Collisions`, `LLM/scenario_normal/llm_safety_scenario.py`, line 220) says "For Front or Back/Behind: wdominant = 1.0". The scorer there has the same condition as here.
  - Test on a copy: with `if direction in ('front', 'rear', 'behind'):` in line 17, only those 6,748 labels change, and the counts of Fig. 3b become 835, 324, 2105, 6868, 30122, 23491. Line 29 (the explanation text) and line 17 of the two older scorers have the same condition.
  - Example: agent 3567 in ESP_Vigo-56_57_T-1 (steps 18-38) is 16.32 m behind and does not come closer (TTC infinite). Its published score is 2. 3,151 `Behind` rows are like this (more than 5 m and more than 5 s) and all have score 2.
- **Ego size.** Every published question says 4.7 m x 1.8 m. The code uses 4.508 m x 1.610 m, and the published distances fit the code (median difference 0.00 m; 4.7 m would give 0.19 m).
- **Train / validation split.** The split is random by row (`random.shuffle`). All validation scenarios are also in the training set, and 99.3 % of the validation rows show an image that is also in a training row (with another agent). A split by scenario would be a stricter test. The paper says that the checkpoint is chosen "on held-out validation data, ensuring robust generalization to unseen driving scenarios" (Section II-C). It does not say which samples were used for Tables I and II.
- **Correction by the authors.** The project page (seen on 2026-12-23, changed the day before) says that the evaluation script had a bug in MAE and QWK, and shows corrected tables that differ from the paper. Neither version was checked here.
- `finetune_preprocess/prepare_dataset_splits.py` reads `*_qwen_finetune_fixed.json`, which no script writes; `prepare_cleaned_dataset_with_images.py` makes the splits instead (90 / 10, as published).
- `run_pipeline.py` (its docstring) offers `--stage vml`; the parser accepts only `vlm`. The README also names `trajectory`, which does not exist.

## Reviewer note (2026-12-23)

- The published dataset was read again with a separate script: 63,745 rows, 888 scenarios and the six counts of Fig. 3b are the same, and the score formula written again from the description gives the published score in all rows.
- **Agents behind the ego car, confirmed.** `Front` and `Behind` rows both have lateral scores of 0. `Front` has weight 1.0 and its 5,565 scores go from 0 to 5; `Behind` has weight 0.5 and none of its 7,004 scores is above 2. With weight 1.0, 6,748 would change, and 5,403 would go from 2 to 4 or 5.
- The split was confirmed too: all validation rows are from scenarios in the training set, and 99.3 % use an image that is also in a training row.
- The criterion file is dated 15:27, before the first run (15:58).
- **Why partial:** the pipeline is reproduced very well, but the results of the paper about language models (Tables I and II, Fig. 5) were not checked.
