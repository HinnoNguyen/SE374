#!/usr/bin/env bash
set -euo pipefail

cd ~/SE374
source .venv/bin/activate

for exp in A_original B1_rajaraman B2_hmchuong
do
    echo "===== START $exp ====="
    date

    if [ -s "results/detection/$exp.csv" ]; then
        echo "Already completed: $exp"
        continue
    fi

    python -u scripts/run_experiment.py \
        --experiment "$exp" \
        --auto-find data/raw \
        --model yolo11s.pt \
        --imgsz 1024 \
        --epochs 50 \
        --batch 8 \
        --workers 4 \
        --device 0

    echo "===== FINISHED $exp ====="
    date
done

for metric in AP50 AP50_95
do
    python -m src.detection.compare \
        A=results/detection/A_original.csv \
        B1=results/detection/B1_rajaraman.csv \
        B2=results/detection/B2_hmchuong.csv \
        --metric "$metric" \
        --out "results/detection/compare_$metric"
done

echo "===== ALL EXPERIMENTS COMPLETED ====="
date
