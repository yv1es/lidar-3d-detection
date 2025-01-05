import torch
import torch.nn as nn
import torch.nn.functional as F


class RefinementLoss(nn.Module):
    """Box regression on foreground ROIs only, objectness on confidently labeled ROIs only.

    Regression: smooth L1 on residuals for IoU >= reg_iou (size terms weighted up).
    Classification: positive if IoU >= pos_iou, negative if IoU <= neg_iou, the rest is ignored.
    """

    def __init__(self, reg_iou=0.55, pos_iou=0.6, neg_iou=0.45, size_weight=3.0, cls_weight=1.0):
        super().__init__()
        self.reg_iou, self.pos_iou, self.neg_iou = reg_iou, pos_iou, neg_iou
        weights = torch.tensor([1.0, 1.0, 1.0, size_weight, size_weight, size_weight, 1.0])
        self.register_buffer("channel_weights", weights)
        self.cls_weight = cls_weight

    def forward(self, pred_residuals, pred_logits, target_residuals, iou):
        foreground = iou >= self.reg_iou
        if foreground.any():
            per_channel = F.smooth_l1_loss(
                pred_residuals[foreground], target_residuals[foreground], reduction="none", beta=1 / 9
            )
            reg_loss = (per_channel * self.channel_weights).sum(1).mean()
        else:
            reg_loss = pred_residuals.sum() * 0.0

        positive = iou >= self.pos_iou
        labeled = positive | (iou <= self.neg_iou)
        if labeled.any():
            cls_loss = F.binary_cross_entropy_with_logits(pred_logits[labeled], positive[labeled].float())
        else:
            cls_loss = pred_logits.sum() * 0.0
        total = reg_loss + self.cls_weight * cls_loss
        return total, {"reg": reg_loss.detach(), "cls": cls_loss.detach()}
