#!/bin/bash
cd /Users/allen/highwaypredict

echo "=== Waiting for current training to finish ==="
while pgrep -f "train_section_model.py" > /dev/null 2>&1; do
    sleep 30
done
echo "Current training finished. $(date)"

echo "=== Backing up original features ==="
cp data/processed/section_features.parquet /tmp/section_features_backup.parquet

echo "=== Adding anticipatory + election features ==="
.venv/bin/python add_anticipatory_features.py 2>&1 | tail -5

echo "=== Replacing features with v2 ==="
mv data/processed/section_features.parquet /tmp/section_features_v1.parquet
mv data/processed/section_features_v2.parquet data/processed/section_features.parquet

echo "=== Training round 2 (with anticipatory features) ==="
.venv/bin/python train_section_model.py 2>&1 | tee logs_train_round2.txt | tail -20

echo "=== Regenerating historical predictions ==="
.venv/bin/python generate_section_predictions.py 2>&1 | tail -5

echo "=== Regenerating future predictions ==="
for i in 0 1 2 3 4 5 6 7; do
    d=$(date -v+${i}d +%Y-%m-%d 2>/dev/null)
    echo "Predicting $d..."
    .venv/bin/python predict_section_future.py --date $d 2>&1 | tail -1
done

echo "=== Overnight v2 pipeline complete ==="
date
