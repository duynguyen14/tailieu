from tools.train_grounded_kie_re import binary_metrics, choose_threshold


def test_re_metrics_show_false_positive_and_false_negative_counts():
    result=binary_metrics([1,1,0,0],[1,0,1,0])
    assert result['f1']==.5
    assert result['false_positive']==1 and result['false_negative']==1


def test_threshold_selection_uses_supplied_validation_labels_only():
    threshold=choose_threshold([0,0,1,1],[.1,.2,.7,.8])
    assert .2<threshold<=.7
    assert binary_metrics([0,0,1,1],[int(v>=threshold) for v in [.1,.2,.7,.8]])['f1']==1
