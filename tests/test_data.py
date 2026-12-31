"""Alignment of the two sensor images, clean targets and pixel-wise supervision."""

import numpy as np
import pytest
import torch
from PIL import Image

from uadfuse import manifest
from uadfuse.student.dataset import (
    AdaptiveBucketBatchSampler,
    MultiModalRestorationDataset,
    adaptive_bucket_collate_fn,
    bucket_collate_fn,
)
from uadfuse.teacher.dataset import MaskImageEditDataset, TaskCollator


@pytest.fixture
def folders(tmp_path):
    # A unique value per pixel makes misaligned crops and flips observable.
    ramp = np.arange(11 * 13, dtype=np.uint8).reshape(11, 13)
    paths = {}
    for key, pixels in (("input_vi", ramp), ("input_ir", 255 - ramp)):
        paths[key] = tmp_path / key
        paths[key].mkdir()
        Image.fromarray(pixels).save(paths[key] / "pair.png")
    return paths


def test_manifest_requires_unique_aligned_pairs(folders):
    ir = folders["input_ir"] / "pair.png"
    Image.new("L", (11, 19)).save(ir)
    with pytest.raises(ValueError, match="sizes differ"):
        manifest.make_records(folders)
    ir.rename(ir.with_name("new.jpg"))
    with pytest.raises(ValueError, match="Unpaired"):
        manifest.make_records(folders)
    Image.new("L", (11, 19)).save(ir.with_name("new.png"))
    with pytest.raises(ValueError, match="Duplicate"):
        manifest.make_records(folders)


@pytest.mark.parametrize("ids", [["same", "same"], ["../outside"]])
def test_manifest_rejects_output_collisions_and_path_traversal(tmp_path, folders, ids):
    row = manifest.make_records(folders)[0]
    path = tmp_path / "pairs.json"
    manifest.write_records(path, [dict(row, id=key) for key in ids])
    with pytest.raises(ValueError, match="Unsafe or duplicate"):
        manifest.read_records(path)


@pytest.fixture
def paired_targets(tmp_path, folders):
    path = tmp_path / "pairs.json"
    folders.update(target_vi=folders["input_vi"], target_ir=folders["input_ir"])
    manifest.write_records(path, manifest.make_records(folders))
    return path


def test_teacher_batch_keeps_modality_order_and_both_targets(paired_targets):
    dataset = MaskImageEditDataset(str(paired_targets), image_size=(8, 8))
    batch = TaskCollator({"fusion": 1.0})([dataset[0]])["fusion"]
    vi, ir = batch["pixel_values_src"].unbind(dim=1)
    assert vi.shape == ir.shape == (1, 3, 8, 8)
    assert not torch.equal(vi, ir)
    torch.testing.assert_close(batch["pixel_values"], vi)
    torch.testing.assert_close(batch["pixel_values_ir"], ir)


@pytest.mark.parametrize("source", ["input", "enhanced"])
def test_student_augmentation_preserves_spatial_alignment(tmp_path, folders, source):
    row = manifest.make_records(folders)[0]
    row.update(reference_fusion=row["input_vi"], confidence_map=row["input_ir"])
    if source == "enhanced":
        # Swap the ramps to distinguish the auxiliary images from the inputs.
        row.update(enhanced_vi=row["input_ir"], enhanced_ir=row["input_vi"])
    path = tmp_path / "train.json"
    manifest.write_records(path, [row])
    sample = MultiModalRestorationDataset("", path, patch_size=8, source_loss_source=source)[0]
    vi, ir = sample["input_vi"], sample["input_ir"]
    assert vi.shape == (3, 8, 8) and ir.shape == (1, 8, 8)
    torch.testing.assert_close(vi[:1] + ir, torch.ones_like(ir))
    torch.testing.assert_close(sample["reference_fusion"], vi)
    torch.testing.assert_close(sample["confidence_map"], ir)
    torch.testing.assert_close(sample["source_vi"], vi if source == "input" else 1 - vi)
    torch.testing.assert_close(sample["source_ir"], ir if source == "input" else 1 - ir)


def test_missing_enhanced_image_is_not_replaced_with_input(paired_targets):
    dataset = MultiModalRestorationDataset("", paired_targets, source_loss_source="enhanced")
    with pytest.raises(KeyError, match="enhanced_vi"):
        dataset[0]


@pytest.mark.parametrize("collate", [bucket_collate_fn, adaptive_bucket_collate_fn])
def test_evaluation_pads_inputs_and_targets_without_teacher(paired_targets, collate):
    dataset = MultiModalRestorationDataset(
        "",
        paired_targets,
        data_type="test",
        load_targets=True,
        load_source=False,
        load_reference_fusion=False,
        load_confidence_map=False,
        required_input_multiple=4,
    )
    item = dataset[0]
    assert (item["h"], item["w"]) == (11, 13)
    batch = collate([item, item])
    for key in ("input", "target"):
        assert batch[f"{key}_vi"].shape == (2, 3, 12, 16)
        assert batch[f"{key}_ir"].shape == (2, 1, 12, 16)
    assert not {"source_vi", "reference_fusion", "confidence_map"}.intersection(batch)


def test_adaptive_batches_respect_padded_pixel_budget(paired_targets):
    row = manifest.read_records(paired_targets)[0]
    manifest.write_records(paired_targets, [dict(row, id=str(i)) for i in range(3)])
    dataset = MultiModalRestorationDataset("", paired_targets, data_type="test")
    # Three rows fit the nominal bucket but only two padded 16 x 16 images fit.
    batches = AdaptiveBucketBatchSampler(dataset, base_bs=2, base_pixels=256, stride=12)
    assert sorted(map(len, batches)) == [1, 2]
