"""V3 temporal ablation. Only the current training process uses this reducer."""
import torch


def weighted_loss(losses, loss_mask=None, reduction="mean"):
    if losses.ndim != 3 or losses.shape[1:] != (50, 6):
        raise ValueError(f"Expected [batch, 50, 6] losses, got {losses.shape}")
    if reduction not in ("mean", "none"):
        raise ValueError(reduction)
    weights = (1 + (torch.arange(50, device=losses.device) < 12)).float()[None, :]
    if loss_mask is not None:
        weights = weights * (~loss_mask)
    weights = weights.unsqueeze(-1).expand_as(losses)
    dims = (0, 1, 2) if reduction == "mean" else (1, 2)
    return (losses * weights).sum(dim=dims) / weights.sum(dim=dims).clamp_min(1)


def install(policy):
    from lerobot.policies.pi05 import modeling_pi05 as pi05

    original = pi05._reduce_training_rtc_loss
    params = [p for p in policy.parameters() if p.requires_grad]
    count = sum(p.numel() for p in params)
    if count != 7554048:
        raise RuntimeError(f"Expected full V3 LoRA with 7554048 parameters, got {count}")

    def reduce_loss(losses, loss_mask, reduction):
        if not policy.training or not torch.is_grad_enabled():
            return original(losses, loss_mask, reduction)
        if not reduce_loss.active:
            print("Temporal12 ACTIVE: steps 1-12 x2, 13-50 x1, normalized valid weights", flush=True)
            reduce_loss.active = True
        return weighted_loss(losses, loss_mask, reduction)

    reduce_loss.active = False
    pi05._reduce_training_rtc_loss = reduce_loss
