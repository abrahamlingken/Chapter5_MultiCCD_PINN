<!-- New file for: Chapter5_MultiCCD_PINN Stage 1B.2 final closure -->
# Model Artifact Loading Note

## Current Artifact Types

The tiny-trained run directory contains both checkpoint styles:

- `Results/Chapter5_Forward_TinyTrain/TH_A/smoke/model_final.pt`
  - type: `full_module`
- `Results/Chapter5_Forward_TinyTrain/TH_A/smoke/model_state_dict.pt`
  - type: `state_dict`

The active model class used by both forms is:

- `Current/Models/ModelClassTorch2.py`
  - public class: `Pinns`

## Reviewer-Friendly Loading Paths

### Option 1: full-module checkpoint

Use when the Chapter 5 project root is on `sys.path` and the active model class
module is importable:

```python
import torch
model = torch.load(
    "Results/Chapter5_Forward_TinyTrain/TH_A/smoke/model_final.pt",
    map_location="cpu",
    weights_only=False,
)
model.eval()
```

### Option 2: state_dict checkpoint

Use when a reviewer prefers not to rely on full-module deserialization:

1. read architecture fields from
   `Results/Chapter5_Forward_TinyTrain/TH_A/smoke/quality_summary.json`
2. instantiate `Current.Models.ModelClassTorch2.Pinns`
3. load
   `Results/Chapter5_Forward_TinyTrain/TH_A/smoke/model_state_dict.pt`

The active validation script now supports both paths:

- `Current/Evaluation/validate_directional_pure_absorption_reference.py`

## Why This Note Exists

The Stage 1B.2 final closure uses `model_final.pt` as the primary trained-model
artifact because it is the most direct runtime checkpoint. The sidecar
`model_state_dict.pt` is retained so external review can stay robust even when
full-module loading is considered too environment-sensitive.

