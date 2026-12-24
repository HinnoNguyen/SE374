#!/usr/bin/env bash
# Full pipeline on one rented GPU box: setup -> download -> convert -> A, B1, B2 (train + eval).
# Needs ~/.kaggle/kaggle.json and "Join Competition" on VinBigData. Re-run safe: finished steps are skipped.
#   bash scripts/run_all.sh                       # defaults (24 GB GPU)
#   BATCH=8 WORKERS=8 bash scripts/run_all.sh     # smaller GPU
#   EPOCHS=1 bash scripts/run_all.sh              # time one epoch first
#   TORCH_INDEX=https://download.pytorch.org/whl/cu128 bash scripts/run_all.sh   # RTX 50xx
set -euo pipefail
cd "$(dirname "$0")/.."

# Same YOLO settings for every experiment, never change between runs.
BATCH=${BATCH:-16} WORKERS=${WORKERS:-12} EPOCHS=${EPOCHS:-50}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}

[ -f ~/.kaggle/kaggle.json ] || { echo "Missing ~/.kaggle/kaggle.json"; exit 1; }
chmod 600 ~/.kaggle/kaggle.json

python -c "import torch" 2>/dev/null || pip install torch torchvision --index-url "$TORCH_INDEX"
pip install -q -r requirements.txt tensorflow-cpu   # tensorflow-cpu only for the hmchuong conversion
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 'CUDA not available: wrong torch build for this GPU')"

[ -d data/raw/vindr_1024 ] || python scripts/download_data.py --what vindr
python scripts/convert_pretrained.py --which all

for exp in A_original B1_rajaraman B2_hmchuong; do
  [ -f "results/detection/$exp.csv" ] && { echo "== $exp already done"; continue; }
  # --resume only if a previous run of this experiment was interrupted
  resume=""; [ -f "runs/vindr/$exp/weights/last.pt" ] && [ ! -f "runs/vindr/$exp/weights/best.pt" ] && resume="--resume"
  python scripts/run_experiment.py --experiment "$exp" --auto-find data/raw --device 0 \
    --batch "$BATCH" --workers "$WORKERS" --epochs "$EPOCHS" $resume
done

python -m src.detection.compare A=results/detection/A_original.csv B1=results/detection/B1_rajaraman.csv \
  B2=results/detection/B2_hmchuong.csv --metric AP50 --out results/detection/compare_AP50
echo "Done. Download: results/ runs/vindr/*/weights/best.pt data/vindr_splits.csv data/vindr_train_sizes.csv"
