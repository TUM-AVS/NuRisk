#!/usr/bin/env bash
# Stages 2-5 with the unchanged scripts of the repository, in the order that
# their inputs need. run_pipeline.py leaves out stage 2,
# filter_close_obstacles_multi.py and csv_to_json_enhanced.py.
set -euo pipefail
RUN="$1"; OUT="$2"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
RISK=/home/yuan/Risk
LOG="$OUT/stages_$RUN.log"
: > "$LOG"
step() {
  echo "[$RUN] $1/$2"
  (cd "$REPO/$1" && shift && python "$@") >> "$LOG" 2>&1
}
step Trajectory_collection main_multi.py
step Safety_metrics_collection safety_multi.py
step CloesdID_identification filter_close_obstacles_multi.py
step CloesdID_identification extract_close_metrics_multi.py
step Riskscore_calculation risk_score_calculator_multi_enhanced.py
step Riskscore_calculation csv_to_json_enhanced.py
python "$HERE/resample_frames.py"
step finetune_preprocess create_groundtruth_dataset.py
step finetune_preprocess prepare_sequential_dataset.py
step finetune_preprocess create_sequential_groundtruth_dataset.py
step finetune_preprocess create_qwen_finetune_dataset.py
step finetune_preprocess clean_existing_dataset.py
step finetune_preprocess prepare_cleaned_dataset_with_images.py
SPLITS="$RISK/qwen_finetune_888_cleaned_splits"
rm -rf /path/to/qwen_finetune_output
mkdir -p /path/to/qwen_finetune_output/dataset_splits
ln -s "$SPLITS/images" /path/to/qwen_finetune_output/images
cp "$SPLITS/train.json" "$SPLITS/eval.json" /path/to/qwen_finetune_output/dataset_splits/
step finetune_preprocess convert_to_vqa_parquet_fixed.py
rm -rf "${OUT:?}/$RUN"
mkdir -p "$OUT/$RUN"
cp "$SPLITS/train.json" "$SPLITS/eval.json" "$SPLITS/dataset_stats.json" "$OUT/$RUN/"
cp "$RISK/logs_new/report.csv" "$OUT/$RUN/stage2_report.csv"
for d in "$RISK"/logs_new/*/; do
  s="$(basename "$d")"
  mkdir -p "$OUT/$RUN/scenarios/$s"
  for f in logs.csv ego_trajectory.csv relative_metrics.csv close_relative_metrics.csv; do
    if [ -f "$d/$f" ]; then cp "$d/$f" "$OUT/$RUN/scenarios/$s/"; fi
  done
done
if [ "$RUN" = planner ]; then
  mkdir -p "$OUT/$RUN/frames"
  find "$SPLITS/images" -name '*.png' | sort | awk 'NR%20==1' \
    | xargs -r -I{} cp {} "$OUT/$RUN/frames/"
fi
