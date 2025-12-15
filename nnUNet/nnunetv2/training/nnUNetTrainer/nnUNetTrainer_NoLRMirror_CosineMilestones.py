from typing import Tuple, Union, List
import math
import torch
from torch.optim.lr_scheduler import _LRScheduler

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class CosineMilestoneScheduler(_LRScheduler):
    """
    Cosine schedule that restarts at specified epoch milestones and anneals to near-zero at each segment end.
    milestones must be a sorted strictly increasing list of epoch indices (1-based or 0-based consistent with step()).
    We assume trainer calls scheduler.step() once per epoch AFTER optimizer.step().
    """

    def __init__(self, optimizer: torch.optim.Optimizer, milestones: List[int], min_lr_scale: float = 1e-2, last_epoch: int = -1):
        self.milestones = list(sorted(milestones))
        self.min_lr_scale = float(min_lr_scale)
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        # current epoch index (starting from 0 after first step)
        e = self.last_epoch  # 0-based epoch counter
        # find current segment [start_e, end_e)
        prev = 0
        for m in self.milestones:
            end_e = m
            if e < end_e:
                seg_len = max(1, end_e - prev)
                t = (e - prev + 1) / seg_len  # in (0,1]
                # cosine from 1.0 -> min_lr_scale within segment
                scale = self.min_lr_scale + (1.0 - self.min_lr_scale) * (0.5 * (1 + math.cos(math.pi * t)))
                return [base_lr * scale for base_lr in self.base_lrs]
            prev = m
        # after last milestone: keep at min_lr_scale
        return [base_lr * self.min_lr_scale for base_lr in self.base_lrs]


class nnUNetTrainer_NoLRMirror_CosineMilestones(nnUNetTrainer):
    """
    - Disables mirroring on the assumed left-right axis (axis 0) by only allowing (1,2)
    - Uses cosine annealing with restarts at exact milestones [30, 50, 80, 150]
    """

    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes = \
            super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        # remove axis 0 (assumed L-R) from mirroring in 3D
        if isinstance(mirror_axes, tuple) and len(mirror_axes) == 3:
            mirror_axes = tuple(ax for ax in mirror_axes if ax != 0)
        self.inference_allowed_mirroring_axes = mirror_axes
        return rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes

    def configure_optimizers(self):
        # force total epochs to 150 for comparable milestones
        self.num_epochs = 150
        optimizer, _ = super().configure_optimizers()
        # milestones aligned to requested checkpoints
        milestones = [30, 50, 80, self.num_epochs]
        scheduler = CosineMilestoneScheduler(optimizer, milestones=milestones, min_lr_scale=1e-2)
        return optimizer, scheduler


