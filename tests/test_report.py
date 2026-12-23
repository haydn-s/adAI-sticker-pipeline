"""The plain-language report must say only what the numbers show."""

import pytest

from adai_sticker.report import describe_attention, describe_disruption, describe_grid


def _grid(rows):
    return {"angles": [-90, 0, 90], "scales": [0.2, 0.4], "success_rate": rows}


@pytest.mark.parametrize(("rows", "expected"), [
    ([[0.1, 0.1, 0.1], [0.9, 0.9, 0.9]], "Rotation matters less than size"),
    ([[0.1, 0.9, 0.1], [0.1, 0.9, 0.1]], "Rotation matters more than size"),
    ([[0.0, 0.4, 0.2], [0.4, 0.8, 0.6]], "Rotation matters about as much as size"),
    ([[0.0, 0.0, 0.01], [0.0, 0.02, 0.0]], "Neither size nor rotation makes much difference"),
])
def test_grid_description_compares_rotation_and_size_from_the_data(rows, expected):
    assert expected in " ".join(describe_grid(_grid(rows)))


@pytest.mark.parametrize("ratio", [0.6, 6.5])
def test_attention_sentence_is_true_for_strong_and_weak_stickers(ratio):
    text = describe_attention({"sticker_area": 0.1, "share_on_sticker": 0.1 * ratio, "ratio": ratio,
                               "method": "Grad-CAM"})
    assert f"{ratio:.1f}x what its size alone would predict" in text and "more than" not in text


def test_disruption_sentence_separates_target_other_labels_and_camera():
    text = describe_disruption("toaster", {"disruption_rate": 0.61, "other_label_rate": 0.05},
                               {"disruption_rate": 0.04})
    assert "61%" in text and "5%" in text and "4%" in text
    assert "wasn't reached" not in text
