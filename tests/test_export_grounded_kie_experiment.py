"""Small code fixtures only; no synthetic benchmark/training dossiers."""
import copy
from pathlib import Path

import pytest

from tests.test_grounded_kie_review import fixture_record
from tools.export_grounded_kie_experiment import project_page, relation_features
from tools.prepare_grounded_kie_training import supervision
from tools.train_kie_ser import SerRecord, masked_word_metrics


def test_unknown_tokens_are_present_but_never_trained_as_o():
    record = fixture_record()
    page = record["input"]["pages"][0]
    page["tokens"].append({"ocr_review_token_id":"unknown", "text":"Unlabelled", "order":99,
                           "bbox":[0,0,1,1], "include_in_extraction":True})
    row = project_page(record,page,supervision(record,[]))
    i = row["words"].index("Unlabelled")
    assert row["labels"][i] == "O" and row["supervision_mask"][i] is False
    assert all(row["supervision_mask"][:i])


def test_ocr_only_collisions_do_not_teach_two_classes_at_the_same_position():
    record = fixture_record()
    # Text offsets differ, but the source OCR position collides.
    record["annotation"]["entities"][1]["ocr_spans"] = copy.deepcopy(record["annotation"]["entities"][0]["ocr_spans"])
    row = project_page(record,record["input"]["pages"][0],supervision(record,[]))
    assert set(row["ocr_collision_entities_masked"]) == {"name","other"}
    assert not row["supervision_mask"][0]


def test_relation_target_and_normalizations_are_not_input_features():
    record=fixture_record()
    rel=copy.deepcopy(record["annotation"]["relations"][3])
    features=relation_features(record,rel)
    rel["decision"]="NO_LINK"
    record["annotation"]["entities"][2]["normalizations"][0]["value"]="UNUSED_TEST_VALUE"
    assert relation_features(record,rel)==features


def test_masked_metrics_preserve_unknown_word_gaps_but_ignore_subword_padding():
    record=SerRecord("unit","doc","page",1,Path("unit.png"),1,1,
                     ["A","unknown","B"],[[0,0,1,1]]*3,
                     ["B-FULL_NAME","O","B-FULL_NAME"],[True,False,True])
    result=masked_word_metrics([[1,9,0,1,9]],[[1,-100,-100,1,-100]],
        records=[record],chunk_metadata=[(0,[0,0,1,2,None])],
        id_to_label={0:"O",1:"B-FULL_NAME"})
    assert result["entity_f1"]==1 and result["scored_words"]==2
    assert result["scored_word_fraction"]==pytest.approx(2/3)
    with pytest.raises(RuntimeError,match="lost"):
        masked_word_metrics([[1]],[[1]],records=[record],chunk_metadata=[(0,[0])],
                            id_to_label={0:"O",1:"B-FULL_NAME"})
