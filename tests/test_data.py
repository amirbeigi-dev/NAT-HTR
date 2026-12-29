import torch
from PIL import Image

from nathtr.data import LineDataset, boundary_target


def test_batch_shapes_and_widths(rows, collate):
    data = LineDataset(rows)
    batch = collate([data[i] for i in range(4)])
    assert batch.pixel_values.shape == (4, 3, 32, 256)
    assert batch.image_widths.tolist() == [96, 128, 160, 192]
    assert batch.boundary_targets.shape == (4, 256 // 16 * 3)
    assert batch.char_lengths.sum() == len(batch.char_targets)


def test_smallest_fitting_bucket_is_used(collate):
    assert collate.bucket([Image.new("RGB", (128, 32))]) == 128
    assert collate.bucket([Image.new("RGB", (129, 32))]) == 256
    assert collate.bucket([Image.new("RGB", (900, 32))]) == 256


def test_right_padding_is_white(collate):
    pixels, width = collate.render(Image.new("RGB", (32, 32), "black"), 128)
    assert width == 32
    assert torch.all(pixels[:, :, 32:] == 1.0)
    assert torch.all(pixels[:, :, :32] == -1.0)


def test_boundary_target_marks_the_space():
    target, mask = boundary_target("ab cd", valid_t=10, total_t=12)
    assert target.argmax() in (4, 5, 6)
    assert mask.sum() == 5
    assert target[8:].sum() == 0
