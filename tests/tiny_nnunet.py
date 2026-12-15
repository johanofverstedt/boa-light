"""Tiny, randomly initialised nnU-Net model folders in the format of the TotalSegmentator v2 weights.

Used by the tests that run the real nnU-Net predictors (standard and streaming) on the CPU:
old-format plans (``UNet_class_name`` etc., converted by nnU-Net at load time), CT
normalization, the default probability resampling and ``fold_<k>/checkpoint_final.pth``.
The network is small (16-voxel patches, 4 base features) but has the same structure as the
real ones, with the logits spread out so that the argmax has many label regions.
"""

from __future__ import annotations

import json
from pathlib import Path


def make_model_folder(folder: Path, num_classes: int, folds=(0,), spacing=(1.5, 1.5, 1.5),
                      patch=(16, 16, 16), base_features: int = 4, label_names=None, seed: int = 0) -> Path:
    import torch
    from dynamic_network_architectures.architectures.unet import PlainConvUNet

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    n_stages = 3
    config = {
        "data_identifier": "nnUNetPlans_3d_fullres",
        "preprocessor_name": "DefaultPreprocessor",
        "batch_size": 2,
        "patch_size": list(patch),
        "median_image_size_in_voxels": [64, 64, 64],
        "spacing": [float(s) for s in spacing[::-1]],  # (z, y, x) like nnU-Net
        "normalization_schemes": ["CTNormalization"],
        "use_mask_for_norm": [False],
        "UNet_class_name": "PlainConvUNet",
        "UNet_base_num_features": base_features,
        "n_conv_per_stage_encoder": [2] * n_stages,
        "n_conv_per_stage_decoder": [1] * (n_stages - 1),
        "num_pool_per_axis": [2, 2, 2],
        "pool_op_kernel_sizes": [[1, 1, 1]] + [[2, 2, 2]] * (n_stages - 1),
        "conv_kernel_sizes": [[3, 3, 3]] * n_stages,
        "unet_max_num_features": 32,
        "resampling_fn_data": "resample_data_or_seg_to_shape",
        "resampling_fn_seg": "resample_data_or_seg_to_shape",
        "resampling_fn_data_kwargs": {"is_seg": False, "order": 3, "order_z": 0, "force_separate_z": None},
        "resampling_fn_seg_kwargs": {"is_seg": True, "order": 1, "order_z": 0, "force_separate_z": None},
        "resampling_fn_probabilities": "resample_data_or_seg_to_shape",
        "resampling_fn_probabilities_kwargs": {"is_seg": False, "order": 1, "order_z": 0, "force_separate_z": None},
        "batch_dice": False,
    }
    plans = {
        "dataset_name": folder.parent.name,
        "plans_name": "nnUNetPlans",
        "original_median_spacing_after_transp": [float(s) for s in spacing[::-1]],
        "original_median_shape_after_transp": [64, 64, 64],
        "image_reader_writer": "NibabelIOWithReorient",
        "transpose_forward": [0, 1, 2],
        "transpose_backward": [0, 1, 2],
        "configurations": {"3d_fullres": config},
        "experiment_planner_used": "ExperimentPlanner",
        "label_manager": "LabelManager",
        "foreground_intensity_properties_per_channel": {
            "0": {"max": 3000.0, "mean": 100.0, "median": 80.0, "min": -1024.0,
                  "percentile_00_5": -900.0, "percentile_99_5": 1500.0, "std": 300.0}
        },
    }
    names = label_names or [f"class_{i}" for i in range(1, num_classes)]
    assert len(names) == num_classes - 1
    dataset = {
        "channel_names": {"0": "CT"},
        "labels": {"background": 0, **{n: i + 1 for i, n in enumerate(names)}},
        "numTraining": 1,
        "file_ending": ".nii.gz",
    }
    (folder / "plans.json").write_text(json.dumps(plans, indent=1))
    (folder / "dataset.json").write_text(json.dumps(dataset, indent=1))

    for k, f in enumerate(folds):
        torch.manual_seed(seed + k)
        feats = [min(base_features * 2**i, 32) for i in range(n_stages)]
        net = PlainConvUNet(
            input_channels=1, n_stages=n_stages, features_per_stage=feats, conv_op=torch.nn.Conv3d,
            kernel_sizes=3, strides=config["pool_op_kernel_sizes"], n_conv_per_stage=2, num_classes=num_classes,
            n_conv_per_stage_decoder=1, conv_bias=True, norm_op=torch.nn.InstanceNorm3d,
            norm_op_kwargs={"eps": 1e-5, "affine": True}, nonlin=torch.nn.LeakyReLU,
            nonlin_kwargs={"inplace": True}, deep_supervision=False,
        )  # fmt: skip
        with torch.no_grad():
            head = net.decoder.seg_layers[-1]
            head.weight.mul_(6)
            head.bias.normal_(0, 0.5)
        fold_dir = folder / f"fold_{f}"
        fold_dir.mkdir(exist_ok=True)
        torch.save(
            {
                "network_weights": net.state_dict(),
                "init_args": {"configuration": "3d_fullres"},
                "trainer_name": "nnUNetTrainerNoMirroring",
                "inference_allowed_mirroring_axes": None,
            },
            fold_dir / "checkpoint_final.pth",
        )
    return folder
