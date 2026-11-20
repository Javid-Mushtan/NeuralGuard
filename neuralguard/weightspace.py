"""
Step 4: WEIGHT-SPACE PROGRAMMING (the core idea of the project).

A model is just a dictionary of weight tensors (its "state_dict").
Here we do arithmetic directly on those weights:

  task_vector  = finetuned_weights - base_weights      ("the new skill")
  merged_model = base_weights + alpha * task_vector    ("add the skill")

alpha = 0   -> original base model
alpha = 1   -> fully fine-tuned model
alpha = 0.5 -> halfway: hopefully learns the new attack AND keeps old ones
"""
import torch


def task_vector(base_sd, finetuned_sd):
    return {k: finetuned_sd[k] - base_sd[k] for k in base_sd}


def apply_task_vector(base_sd, tv, alpha: float):
    return {k: base_sd[k] + alpha * tv[k] for k in base_sd}


def layer_change_report(before_sd, after_sd):
    """How much did each layer change? (used for weight-anomaly monitoring)"""
    rows = []
    for k in before_sd:
        diff = (after_sd[k] - before_sd[k]).float()
        base_norm = before_sd[k].float().norm().item()
        rows.append({
            "layer": k,
            "l2_change": diff.norm().item(),
            "relative_change": diff.norm().item() / (base_norm + 1e-12),
            "max_abs_change": diff.abs().max().item(),
            "n_changed": int((diff != 0).sum().item()),
            "n_params": diff.numel(),
        })
    return rows


def flatten(sd):
    return torch.cat([v.flatten().float() for v in sd.values()])
