#!/usr/bin/env bash
set -euo pipefail

python -m evidence_survival.cli demo
python -m evidence_survival.cli embed --backend hash
python -m evidence_survival.cli train \
  --train-config configs/train_smoke.yaml \
  --allow-smoke-embeddings
python -m evidence_survival.cli packets \
  --train-config configs/train_smoke.yaml \
  --checkpoint outputs/smoke_survival/best.pt \
  --limit 2 \
  --allow-smoke-embeddings
python -m evidence_survival.cli critic --mode mock --overwrite
python -m evidence_survival.cli selector \
  --train-config configs/train_smoke.yaml \
  --survival-checkpoint outputs/smoke_survival/best.pt \
  --prognosis-critic-scores outputs/prognosis_critic/critic_scores.jsonl \
  --epochs 2 \
  --output outputs/smoke_selector \
  --allow-smoke-embeddings
python -m evidence_survival.cli evaluate \
  --train-config configs/train_smoke.yaml \
  --checkpoint outputs/smoke_survival/best.pt \
  --selector outputs/smoke_selector/best.pt \
  --out outputs/smoke_evaluation \
  --allow-smoke-embeddings
python -m evidence_survival.cli report \
  --patient-id demo-001 \
  --train-config configs/train_smoke.yaml \
  --checkpoint outputs/smoke_survival/best.pt \
  --selector outputs/smoke_selector/best.pt \
  --prognosis-critic-scores outputs/prognosis_critic/critic_scores.jsonl \
  --out outputs/smoke_reports \
  --allow-smoke-embeddings

echo "Smoke pipeline completed: outputs/smoke_evaluation and outputs/smoke_reports"
