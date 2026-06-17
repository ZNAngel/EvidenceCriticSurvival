# Method Overview

## 1. Evidence Nodes

Each ROI is represented as an evidence node containing:

- an ROI image;
- a morphology description;
- ten structured morphology scores;
- five spatial and provenance features;
- eight critic reliability features.

## 2. Multimodal Fusion

Frozen visual and text embeddings are projected into one hidden space. A
learned gate combines visual and textual evidence. Structured, spatial, and
critic representations are added as residual evidence channels.

## 3. Survival Learning

Gated attention aggregates ROI nodes into a patient representation. The model
contains:

- a Cox risk head for relative risk ordering;
- a discrete hazard head for censored survival likelihood;
- an ROI contribution head for local evidence interpretation;
- an evidence-quality head supervised by critic reliability.

## 4. Outcome-Blind Prognosis Critic

The critic receives no observed survival time and no event status. Its packet
contains:

- model risk and survival predictions;
- selected ROI descriptions and structured evidence;
- attention values;
- local ROI contribution values;
- visual-text cosine similarity;
- ROI reliability;
- leave-one-ROI-out prediction changes;
- prediction stability and attention concentration.

The critic returns structured JSON scores and a bounded reward.

## 5. Budget-Aware ROI Selector

The survival model is frozen before selector training. At each step the policy
selects an unvisited ROI or stops. Its reward combines:

```text
survival log likelihood
+ critic reliability
+ diagnostic value
+ spatial coverage
+ prognosis critic reward
- ROI cost
```

The optimization uses group-relative normalized advantages, clipped policy
ratios, entropy regularization, and a reference-policy penalty.

## 6. Interpretation Boundary

Attention and local risk contributions are not causal explanations. The
Evidence Packet therefore includes leave-one-out changes, and reports should
distinguish local head outputs from patient-level counterfactual effects.
