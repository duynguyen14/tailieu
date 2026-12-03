from __future__ import annotations

import pytest

from tools.predict_kie_ser import decode_bio_entities, model_inputs_to_device, scored_label_runs


def test_prediction_scoring_never_treats_unknown_placeholders_as_o():
    p,r=scored_label_runs([1,99,1],[1,0,1],[True,False,True])
    assert p==[[1],[1]] and r==[[1],[1]]
    assert scored_label_runs([1,2],[1,2])==([[1,2]],[[1,2]])
    with pytest.raises(ValueError,match="supervision_mask"):
        scored_label_runs([1],[1],[1])


class FakeTensor:
    def __init__(self, shape=(1,)) -> None:
        self.device = None
        self.shape = shape
        self.ndim = len(shape)

    def to(self, device):
        self.device = device
        return self

    def repeat(self, *repeats):
        self.shape = tuple(
            size * multiplier for size, multiplier in zip(self.shape, repeats)
        )
        return self


class FakeTorch:
    @staticmethod
    def stack(items, dim=0):
        assert dim == 0
        return FakeTensor((len(items),) + items[0].shape)


def test_model_inputs_ignore_processor_overflow_metadata_lists() -> None:
    input_ids = FakeTensor((2, 512))
    bbox = FakeTensor((2, 512, 4))
    pixel_values = FakeTensor((2, 3, 224, 224))
    result = model_inputs_to_device(
        {
            "input_ids": input_ids,
            "attention_mask": FakeTensor(),
            "bbox": bbox,
            "pixel_values": pixel_values,
            "overflow_to_sample_mapping": [0, 0],
            "overflowing_tokens": [[1, 2, 3]],
        },
        "cuda:0",
    )

    assert set(result) == {"input_ids", "attention_mask", "bbox", "pixel_values"}
    assert input_ids.device == "cuda:0"
    assert bbox.device == "cuda:0"
    assert pixel_values.device == "cuda:0"


def test_model_inputs_stack_and_repeat_list_pixel_values_for_chunks() -> None:
    result = model_inputs_to_device(
        {
            "input_ids": FakeTensor((3, 512)),
            "attention_mask": FakeTensor((3, 512)),
            "bbox": FakeTensor((3, 512, 4)),
            "pixel_values": [FakeTensor((3, 224, 224))],
        },
        "cuda:0",
        torch_module=FakeTorch(),
    )

    assert result["pixel_values"].shape == (3, 3, 224, 224)
    assert result["pixel_values"].device == "cuda:0"


def test_decode_bio_entities_repairs_orphan_i_and_merges_bbox() -> None:
    entities = decode_bio_entities(
        ["NGUYEN", "VAN", "A", "Male"],
        [[10, 10, 30, 20], [31, 10, 50, 20], [51, 10, 60, 20], [10, 30, 30, 40]],
        ["I-FULL_NAME", "I-FULL_NAME", "I-FULL_NAME", "B-GENDER"],
        [0.8, 0.9, 1.0, 0.95],
        pixel_boxes=[[100, 100, 300, 200], [310, 100, 500, 200], [510, 100, 600, 200], [100, 300, 300, 400]],
    )

    assert len(entities) == 2
    assert entities[0].label == "FULL_NAME"
    assert entities[0].value == "NGUYEN VAN A"
    assert entities[0].bbox == [10, 10, 60, 20]
    assert entities[0].pixel_bbox == [100, 100, 600, 200]
    assert entities[0].confidence == pytest.approx(0.9)
    assert entities[1].label == "GENDER"


def test_decode_bio_entities_breaks_on_outside_label() -> None:
    entities = decode_bio_entities(
        ["Alice", "and", "Bob"],
        [[1, 1, 2, 2], [3, 1, 4, 2], [5, 1, 6, 2]],
        ["B-FULL_NAME", "O", "B-FULL_NAME"],
        [0.9, 0.99, 0.8],
    )

    assert [item.value for item in entities] == ["Alice", "Bob"]
