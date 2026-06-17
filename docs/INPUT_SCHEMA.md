# Input Schema

The stable public interface consists of two CSV files.

## patients.csv

Required columns:

| Column | Meaning |
|---|---|
| `patient_id` | Unique patient identifier |
| `time` | Observed time in months |
| `event` | `1` for observed event, `0` for right censoring |
| `split` | `train`, `val`, or `test` |

Recommended columns:

| Column | Meaning |
|---|---|
| `quality_flag` | Cohort quality status |
| `num_evidence_nodes` | Number of retained ROI nodes |

All slides from one patient must remain in the same split.

## evidence_nodes.csv

Identity and text columns:

```text
patient_id,roi_id,slide_id,grid_id,image_path,description,
selection_reason,diagnostic_question,recommended_action,roi_group
```

Structured morphology columns, each normalized to `[0, 1]`:

```text
tumor_score
diagnostic_value
necrosis_score
poor_differentiation_score
lymphocyte_infiltration_score
intestinal_type_score
diffuse_type_score
signet_ring_cell_score
artifact_score
uncertainty
```

Spatial and provenance columns:

```text
spatial_x
spatial_y
spatial_magnification
spatial_direct_coordinate
spatial_center_rank
```

ROI critic columns:

```text
critic_visual_support
critic_diagnostic_value
critic_artifact_penalty
critic_uncertainty
critic_tumor_supported
critic_morphology_supported
critic_needs_20x
critic_reliability
critic_comment
```

`image_path` may be absolute or relative to the repository root. Production
datasets should use stable relative paths whenever possible.

## Optional Legacy Builder

`ecs build` adapts separate ROI, evidence, survival, and ROI-critic files into
the stable two-table interface. Its default paths are defined in
`configs/data.yaml`.

For new integrations, constructing `patients.csv` and `evidence_nodes.csv`
directly is simpler and less coupled to any upstream WSI agent.
