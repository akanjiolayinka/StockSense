from analysis.transfer_analysis import compare_transfer


def test_transfer_analysis_respects_metric_direction():
    independent = {
        "segmentation": {"mIoU": 0.5},
        "depth": {"AbsRel": 0.2},
        "normals": {"mean_angle_deg": 20.0},
    }
    joint = {
        "segmentation": {"mIoU": 0.51},
        "depth": {"AbsRel": 0.22},
        "normals": {"mean_angle_deg": 19.0},
    }

    report = compare_transfer(independent, joint)

    assert report["segmentation"]["transfer"] == "positive"
    assert report["depth"]["transfer"] == "negative"
    assert report["normals"]["transfer"] == "positive"
