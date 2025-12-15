from typing import Union, Tuple, List
import numpy as np
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from batchgeneratorsv2.helpers.scalar_type import RandomScalar
from batchgeneratorsv2.transforms.base.basic_transform import BasicTransform
from batchgeneratorsv2.transforms.intensity.brightness import MultiplicativeBrightnessTransform
from batchgeneratorsv2.transforms.intensity.contrast import ContrastTransform, BGContrast
from batchgeneratorsv2.transforms.intensity.gaussian_noise import GaussianNoiseTransform
from batchgeneratorsv2.transforms.noise.gaussian_blur import GaussianBlurTransform
from batchgeneratorsv2.transforms.spatial.mirroring import MirrorTransform
from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform
from batchgeneratorsv2.transforms.utils.nnunet_masking import MaskImageTransform
from batchgeneratorsv2.transforms.utils.pseudo2d import Convert3DTo2DTransform, Convert2DTo3DTransform
from batchgeneratorsv2.transforms.utils.random import RandomTransform
from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
from batchgeneratorsv2.transforms.utils.deep_supervision_downsampling import DownsampleSegForDSTransform


class nnUNetTrainer_NoLRMirror_StrongerIntensity(nnUNetTrainer):
    """Disable LR mirror (remove axis 0) and use stronger intensity jittering (noise/contrast/brightness)."""

    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes = \
            super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        if isinstance(mirror_axes, tuple) and len(mirror_axes) == 3:
            mirror_axes = tuple(ax for ax in mirror_axes if ax != 0)
        self.inference_allowed_mirroring_axes = mirror_axes
        return rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes

    @staticmethod
    def get_training_transforms(
        patch_size: Union[np.ndarray, Tuple[int]],
        rotation_for_DA: RandomScalar,
        deep_supervision_scales: Union[List, Tuple, None],
        mirror_axes: Tuple[int, ...],
        do_dummy_2d_data_aug: bool,
        use_mask_for_norm: List[bool] = None,
        is_cascaded: bool = False,
        foreground_labels: Union[Tuple[int, ...], List[int]] = None,
        regions: List[Union[List[int], Tuple[int, ...], int]] = None,
        ignore_label: int = None,
    ) -> BasicTransform:
        transforms = []
        if do_dummy_2d_data_aug:
            transforms.append(Convert3DTo2DTransform())
            patch_size_spatial = patch_size[1:]
        else:
            patch_size_spatial = patch_size
        transforms.append(SpatialTransform(patch_size_spatial, patch_center_dist_from_border=0, random_crop=False,
                                           p_elastic_deform=0, p_rotation=0.25, rotation=rotation_for_DA,
                                           p_scaling=0.25, scaling=(0.65, 1.5), p_synchronize_scaling_across_axes=1,
                                           bg_style_seg_sampling=False))
        if do_dummy_2d_data_aug:
            transforms.append(Convert2DTo3DTransform())
        # Stronger intensity jitter
        transforms.append(RandomTransform(GaussianNoiseTransform(noise_variance=(0, 0.15), p_per_channel=1, synchronize_channels=True), apply_probability=0.2))
        transforms.append(RandomTransform(GaussianBlurTransform(blur_sigma=(0.5, 1.2), synchronize_channels=False, synchronize_axes=False, p_per_channel=0.6, benchmark=True), apply_probability=0.25))
        transforms.append(RandomTransform(MultiplicativeBrightnessTransform(multiplier_range=BGContrast((0.6, 1.4)), synchronize_channels=False, p_per_channel=1), apply_probability=0.2))
        transforms.append(RandomTransform(ContrastTransform(contrast_range=BGContrast((0.6, 1.4)), preserve_range=True, synchronize_channels=False, p_per_channel=1), apply_probability=0.2))
        if mirror_axes is not None and len(mirror_axes) > 0:
            transforms.append(MirrorTransform(allowed_axes=mirror_axes))
        if use_mask_for_norm is not None and any(use_mask_for_norm):
            transforms.append(MaskImageTransform(apply_to_channels=[i for i in range(len(use_mask_for_norm)) if use_mask_for_norm[i]], channel_idx_in_seg=0, set_outside_to=0))
        from batchgeneratorsv2.transforms.utils.remove_label import RemoveLabelTansform
        transforms.append(RemoveLabelTansform(-1, 0))
        if deep_supervision_scales is not None:
            transforms.append(DownsampleSegForDSTransform(ds_scales=deep_supervision_scales))
        return ComposeTransforms(transforms)


