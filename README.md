# EvidenceCriticSurvival

EvidenceCriticSurvival is a research framework for **critic-guided,
budget-aware WSI evidence learning for time-to-event survival prediction**.

The framework does not ask an LLM to guess an exact survival time. It trains a
survival model from observed time-to-event labels, while an outcome-blind LLM
critic evaluates whether selected pathology evidence faithfully supports the
model prediction.

## Method

```text
ROI images + morphology descriptions
  -> frozen visual/text embeddings
  -> multimodal evidence fusion
  -> attention MIL survival model
  -> outcome-blind intermediate-state packets
  -> prognosis evidence critic
  -> group-relative budget-aware ROI selector
  -> survival predictions + auditable evidence chain
```

The trainable survival model combines:

- frozen visual embeddings, such as UNI2-h;
- frozen text embeddings, such as Qwen3-Embedding;
- structured morphology scores;
- spatial and ROI provenance features;
- critic-derived evidence reliability;
- Cox partial likelihood and discrete-time survival likelihood.

The ROI selector is a small policy network. It uses group-normalized
advantages, a clipped policy objective, a reference-policy penalty, and a
reward combining survival likelihood, evidence quality, spatial coverage,
critic feedback, and ROI cost.

## Repository Scope

This public repository starts from standardized ROI evidence and patient
survival tables. Raw WSI tiling and institution-specific pathology agents are
treated as upstream data preparation.

The repository intentionally excludes:

- patient data and WSI files;
- generated outputs and caches;
- model weights;
- API credentials and private endpoints;
- legacy project-specific wrappers.

## Installation

```bash
git clone <repository-url>
cd EvidenceCriticSurvival
python -m pip install -e ".[dev]"
```

Install local encoder support when needed:

```bash
python -m pip install -e ".[encoders,dev]"
```

The CLI entry point is:

```bash
ecs --help
```

## Smoke Test

The smoke path uses synthetic data, deterministic hash embeddings, and a
deterministic mock critic. It is for engineering verification only.

Run the complete smoke pipeline with one command:

```powershell
.\scripts\run_smoke.ps1
```

Linux/macOS:

```bash
bash scripts/run_smoke.sh
```

The equivalent individual commands are:

```bash
ecs demo
ecs embed --backend hash
ecs train \
  --train-config configs/train_smoke.yaml \
  --allow-smoke-embeddings
ecs packets \
  --train-config configs/train_smoke.yaml \
  --checkpoint outputs/smoke_survival/best.pt \
  --limit 2 \
  --allow-smoke-embeddings
ecs critic --mode mock --overwrite
ecs selector \
  --train-config configs/train_smoke.yaml \
  --survival-checkpoint outputs/smoke_survival/best.pt \
  --prognosis-critic-scores outputs/prognosis_critic/critic_scores.jsonl \
  --epochs 2 \
  --output outputs/smoke_selector \
  --allow-smoke-embeddings
ecs evaluate \
  --train-config configs/train_smoke.yaml \
  --checkpoint outputs/smoke_survival/best.pt \
  --selector outputs/smoke_selector/best.pt \
  --out outputs/smoke_evaluation \
  --allow-smoke-embeddings
ecs report \
  --patient-id demo-001 \
  --train-config configs/train_smoke.yaml \
  --checkpoint outputs/smoke_survival/best.pt \
  --selector outputs/smoke_selector/best.pt \
  --prognosis-critic-scores outputs/prognosis_critic/critic_scores.jsonl \
  --out outputs/smoke_reports \
  --allow-smoke-embeddings
```

PowerShell users can run the same commands on one line or use backticks
instead of backslashes.

## Real Data Workflow

Prepare the two stable input tables described in
[docs/INPUT_SCHEMA.md](docs/INPUT_SCHEMA.md):

```text
data/processed/evidence_nodes.csv
data/processed/patients.csv
```

Place local encoder weights under:

```text
models/UNI2-h/
models/Qwen3-Embedding-0.6B/
```

Then run:

```bash
ecs embed
ecs train
ecs packets --samples-per-patient 6
ecs critic --mode openai --overwrite
ecs selector \
  --prognosis-critic-scores outputs/prognosis_critic/critic_scores.jsonl
ecs evaluate --selector outputs/selector_grpo/best.pt
ecs report \
  --all-patients \
  --selector outputs/selector_grpo/best.pt \
  --prognosis-critic-scores outputs/prognosis_critic/critic_scores.jsonl
```

## Prognosis Critic Configuration

The public configuration contains no provider credentials. Configure any
OpenAI-compatible endpoint with environment variables:

```bash
export PROGNOSIS_CRITIC_BASE_URL=https://api.example.com/v1
export PROGNOSIS_CRITIC_API_KEY=...
export PROGNOSIS_CRITIC_MODEL=...
```

PowerShell:

```powershell
$env:PROGNOSIS_CRITIC_BASE_URL = "https://api.example.com/v1"
$env:PROGNOSIS_CRITIC_API_KEY = "..."
$env:PROGNOSIS_CRITIC_MODEL = "..."
```

The critic packet excludes observed survival time and event status. The critic
assesses evidence sufficiency, prediction-evidence consistency, attention
faithfulness, visual-text alignment, counter-evidence handling, and
overconfidence risk.

## Evaluation

The current implementation reports:

- Harrell-style concordance index;
- complete-case Brier scores at 12, 36, and 60 months;
- full-evidence versus budgeted-selector performance;
- average selected ROI count.

Publication-quality studies should additionally implement IPCW Brier score,
integrated Brier score, calibration, bootstrap confidence intervals,
patient-level cross-validation, and independent external validation.

## Reproducibility and Safety

- Hash embeddings are explicitly marked as non-scientific.
- Scientific commands reject smoke checkpoints unless explicitly overridden.
- The Prognosis Critic can run in deterministic mock mode.
- API responses are cached and required to parse as JSON.
- Patient outcomes are never included in critic packets.
- All trainable normalization statistics are fitted on the training split.

This software is for research use only. It is not validated for diagnosis,
treatment selection, prognosis counseling, or any other clinical decision.

## Documentation

- [Method overview](docs/METHOD.md)
- [Input schema](docs/INPUT_SCHEMA.md)
- [External model licenses](docs/MODEL_LICENSES.md)
- [Chinese quick start](README_CN.md)

## License

Repository code is released under the MIT License. External model weights and
datasets remain subject to their original licenses and access requirements.
