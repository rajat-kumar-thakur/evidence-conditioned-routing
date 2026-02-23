"""
Custom loss functions for AdaptiveRAG router training.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Downweights easy (majority-class) examples and focuses learning
    on hard-to-classify minority examples.

    Reference: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017.
    """

    def __init__(
        self,
        alpha: torch.Tensor = None,
        gamma: float = 2.0,
        reduction: str = "mean"
    ):
        """
        Args:
            alpha: Per-class weights tensor of shape (num_classes,).
                   If None, all classes weighted equally.
            gamma: Focusing parameter. gamma=0 reduces to standard CE.
                   Higher gamma increases focus on hard examples.
            reduction: 'mean', 'sum', or 'none'.
        """
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction

        if alpha is not None:
            if not isinstance(alpha, torch.Tensor):
                alpha = torch.tensor(alpha, dtype=torch.float32)
            self.register_buffer("alpha", alpha)
        else:
            self.alpha = None

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute focal loss.

        Args:
            inputs: Logits of shape (N, C) where C is num_classes.
            targets: Class indices of shape (N,).

        Returns:
            Scalar loss (if reduction='mean' or 'sum') or per-sample loss (N,).
        """
        log_probs = F.log_softmax(inputs, dim=1)
        probs = torch.exp(log_probs)

        # Gather the log-prob and prob for the true class
        targets_one_hot = F.one_hot(targets, num_classes=inputs.size(1)).float()
        p_t = (probs * targets_one_hot).sum(dim=1)
        log_p_t = (log_probs * targets_one_hot).sum(dim=1)

        # Focal modulating factor
        focal_weight = (1.0 - p_t) ** self.gamma

        # Apply per-class alpha weighting
        if self.alpha is not None:
            alpha_t = self.alpha.gather(0, targets)
            focal_weight = alpha_t * focal_weight

        loss = -focal_weight * log_p_t

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss
