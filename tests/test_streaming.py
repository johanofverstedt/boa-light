"""Streaming inference (nnU-Net >= 2.9) vs. the exact BOA path, with real torch and nnU-Net on the CPU.

Uses tiny randomly initialised networks in the TotalSegmentator weight format (tiny_nnunet.py).
Random networks have many near-ties between classes, so the agreement thresholds here are
looser than what trained models give (the paper reports 0-3 differing voxels per scan in fp32).
Skipped without torch or without nnunetv2 >= 2.9.
"""

import types
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not hasattr(torch, "nn") or not hasattr(torch, "manual_seed"):  # stub torch of the other tests
    pytest.skip("real torch needed", allow_module_level=True)
pytest.importorskip("nnunetv2.inference.predict_streaming")

from boa_light.models import NETWORKS  # noqa: E402
from boa_light.predictor import ModelPool  # noqa: E402
from boa_light.weights import model_folder  # noqa: E402
from conftest import _synthetic_ct  # noqa: E402
from tiny_nnunet import make_model_folder  # noqa: E402

NUM_CLASSES = 40  # > 4 features: the feature ring applies to the single-fold model


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    root = tmp_path_factory.mktemp("weights")
    make_model_folder(model_folder(NETWORKS[291], root), NUM_CLASSES, folds=(0,))
    make_model_folder(model_folder(NETWORKS[542], root), 10, folds=(0, 1, 2), spacing=(1.5, 1.5, 5.0))
    return root


def _img(spacing):
    data = np.asanyarray(_synthetic_ct().dataobj)[:60, :56, :50].astype(np.int32)
    return nib.Nifti1Image(data, np.diag([*spacing, 1.0]))


def _fp64_reference(pool, task_id, img, folds):
    """The exact path with the sliding window accumulated in float64 (nnU-Net uses float16)."""
    from nnunetv2.inference.sliding_window_prediction import compute_gaussian

    def sliding_window(self, data, slicers, do_on_device=True):
        net = self.network.double()
        data = data.double()
        acc = torch.zeros((self.label_manager.num_segmentation_heads, *data.shape[1:]), dtype=torch.float64)
        n = torch.zeros(data.shape[1:], dtype=torch.float64)
        g = compute_gaussian(tuple(self.configuration_manager.patch_size), sigma_scale=1.0 / 8,
                             value_scaling_factor=10, device="cpu", dtype=torch.float64)  # fmt: skip
        for sl in slicers:
            acc[sl] += net(data[sl][None])[0] * g
            n[sl[1:]] += g
        return acc / n

    predictor = pool.get(task_id, folds, 0.5)
    predictor._internal_predict_sliding_window_return_logits = types.MethodType(sliding_window, predictor)
    pool.fast_export = False
    try:
        return pool.predict(task_id, img, folds=folds, step_size=0.5)
    finally:
        predictor.network.float()


@pytest.mark.parametrize("spacing", [(1.5, 1.5, 1.5), (1.2, 1.2, 2.5)])  # 2nd: nnU-Net resamples internally
def test_streaming_matches_exact_path(weights, spacing):
    img = _img(spacing)
    exact = ModelPool("cpu", weights, streaming=False).predict(291, img, folds=(0,), step_size=0.5)
    stream = ModelPool("cpu", weights, streaming=True).predict(291, img, folds=(0,), step_size=0.5)
    stream32 = ModelPool("cpu", weights, streaming=True, fp32_ring=True).predict(291, img, folds=(0,), step_size=0.5)
    assert stream.shape == exact.shape == img.shape and stream.dtype == np.uint8
    assert np.mean(stream != exact) < 0.005
    # The differences are rounding, not errors: both streaming variants are closer to exact
    # (float64) arithmetic than nnU-Net's standard predictor with its float16 accumulation.
    ref = _fp64_reference(ModelPool("cpu", weights, streaming=False), 291, img, (0,))
    assert np.sum(stream32 != ref) < np.sum(stream != ref) <= np.sum(exact != ref)


def test_streaming_fold_ensemble(weights):
    img = _img((1.5, 1.5, 5.0))
    exact = ModelPool("cpu", weights, streaming=False).predict(542, img, folds=(0, 1, 2), step_size=0.5)
    stream = ModelPool("cpu", weights, streaming=True).predict(542, img, folds=(0, 1, 2), step_size=0.5)
    assert np.mean(stream != exact) < 0.005


def test_export_folds_after_streaming(weights):
    """--export-folds takes the exact path; it must work on a predictor already used for streaming."""
    img = _img((1.5, 1.5, 5.0))
    pool = ModelPool("cpu", weights, streaming=True)
    pool.predict(542, img, folds=(0, 1, 2), step_size=0.5)  # detaches the output layer (feature ring)
    seg, per_fold = pool.predict(542, img, folds=(0, 1, 2), step_size=0.5, return_folds=True)
    ref_seg, ref_folds = ModelPool("cpu", weights, streaming=False).predict(
        542, img, folds=(0, 1, 2), step_size=0.5, return_folds=True
    )
    np.testing.assert_array_equal(seg, ref_seg)
    for f in (0, 1, 2):
        np.testing.assert_array_equal(per_fold[f], ref_folds[f])
    again = pool.predict(542, img, folds=(0, 1, 2), step_size=0.5)  # streaming again afterwards
    assert np.mean(again != ref_seg) < 0.005


def test_shared_preprocessing_with_streaming(weights):
    img = _img((1.5, 1.5, 1.5))
    pool = ModelPool("cpu", weights, streaming=True)
    plain = pool.predict(291, img, folds=(0,), step_size=0.5)
    shared = [pool.predict(291, img, folds=(0,), step_size=0.5, shared_input=True) for _ in range(2)]
    for s in shared:
        np.testing.assert_array_equal(s, plain)


def test_falls_back_without_streaming(weights, monkeypatch):
    import boa_light.predictor as predictor

    monkeypatch.setattr(predictor, "streaming_available", lambda: False)
    pool = ModelPool("cpu", weights, streaming=True)
    assert not pool.streaming
    exact = ModelPool("cpu", weights, streaming=False).predict(291, _img((1.5,) * 3), folds=(0,), step_size=0.5)
    np.testing.assert_array_equal(pool.predict(291, _img((1.5,) * 3), folds=(0,), step_size=0.5), exact)


# --------------------------------------------------------------------------- #
# --total-single: one 117-class "total" model (network 839), labels mapped by name
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def single_weights(tmp_path_factory):
    """A tiny network 839 whose dataset.json numbers the total classes in reverse order."""
    from boa_light.class_maps import class_map

    root = tmp_path_factory.mktemp("single")
    names = [class_map["total"][i] for i in sorted(class_map["total"], reverse=True)]
    make_model_folder(model_folder(NETWORKS[839], root), len(names) + 1, folds=(0,), label_names=names)
    return root, names


def test_total_single_labels_mapped_by_name(single_weights):
    from boa_light.class_maps import class_map

    root, names = single_weights
    img = _img((1.2, 1.2, 2.5))  # not the model spacing: nnU-Net resamples, streaming resamples back
    seg = ModelPool("cpu", root, streaming=True).predict(839, img, folds=(0,), step_size=0.8)
    pool_raw = ModelPool("cpu", root, streaming=True)
    pool_raw.get(839, (0,), 0.8).boa_light_lut = None  # the network's own label ids
    inv = {n: i for i, n in class_map["total"].items()}
    expected = np.zeros(256, dtype=np.uint8)
    for model_id, name in enumerate(names, start=1):
        expected[model_id] = inv[name]
    np.testing.assert_array_equal(seg, expected[pool_raw.predict(839, img, folds=(0,), step_size=0.8)])
    assert set(np.unique(seg)) - {0} <= set(class_map["total"])


def test_total_single_pipeline(single_weights, tmp_path):
    from boa_light.pipeline import Options, analyze

    root, _ = single_weights
    src = tmp_path / "ct.nii.gz"
    nib.save(_synthetic_ct(), src)
    res = analyze(src, tmp_path / "out", Options(models="total", total_single=True, device="cpu", download=False,
                                                 weights_root=root, progress=False))  # fmt: skip
    seg = res.segmentations["total"]
    assert seg.shape == _synthetic_ct().shape
    assert (tmp_path / "out" / "total.nii.gz").is_file()
    assert res.stats["total_single"] and res.stats["streaming"]


def test_total_single_rejects_fast_total():
    from boa_light.pipeline import Options, analyze

    with pytest.raises(ValueError, match="cannot be combined"):
        analyze(_synthetic_ct(), None, Options(models="total", total_single=True, fast_total=True))


def test_import_weights_zip(single_weights, tmp_path):
    import shutil
    import zipfile

    from boa_light import weights

    root, _ = single_weights
    zpath = tmp_path / "w.zip"
    src = root / NETWORKS[839].folder
    with zipfile.ZipFile(zpath, "w") as zf:
        for f in src.rglob("*"):
            zf.write(f, Path("release") / f.relative_to(root))
    target = tmp_path / "weights"
    assert not weights.is_available(839, target)
    assert weights.import_zip(zpath, target) == [839]
    assert weights.is_available(839, target)
    with pytest.raises(RuntimeError, match="import-weights"):
        weights.download(839, tmp_path / "empty")
    shutil.rmtree(target)


def test_streaming_is_opt_in(weights):
    from boa_light.cli import build_parser
    from boa_light.pipeline import Options

    assert not Options().streaming
    assert not ModelPool("cpu", weights).streaming
    args = build_parser().parse_args(["run", "in.nii.gz", "out"])
    assert not args.streaming
    assert build_parser().parse_args(["run", "in.nii.gz", "out", "--streaming"]).streaming
    build_parser().parse_args(["run", "in.nii.gz", "out", "--no-streaming"])  # still accepted (old default)
