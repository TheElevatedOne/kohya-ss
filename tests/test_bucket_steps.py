"""The GUI names a bucket step the trainer would reject, before it starts."""

import pytest

from kohya_gui_v2.bucket_steps import bucket_step_problem, required_multiple


@pytest.mark.parametrize(
    "script, need",
    [
        ("sd-scripts/train_network.py", 64),
        ("sd-scripts/sdxl_train_network.py", 32),
        ("sd-scripts/flux_train_network.py", 32),
        ("sd-scripts/anima_train_network.py", 16),
    ],
)
def test_the_multiple_comes_from_the_trainer(script, need):
    assert required_multiple(script) == need


def test_sdxl_rejects_16_and_suggests_neighbours():
    values = {"enable_bucket": True, "bucket_reso_steps": 16}
    msg = bucket_step_problem("sd-scripts/sdxl_train_network.py", values)
    assert "multiple of 32" in msg and "Use 32 or 64" in msg
    # 96 is not a multiple of 64 (SD1.5): the neighbours are 64 and 128.
    values["bucket_reso_steps"] = 96
    assert "Use 64 or 128" in bucket_step_problem("sd-scripts/train_network.py", values)
    values["bucket_reso_steps"] = 100
    assert "Use 96 or 128" in bucket_step_problem("sd-scripts/sdxl_train_network.py", values)


def test_fine_values_and_no_bucketing_pass():
    sdxl = "sd-scripts/sdxl_train_network.py"
    assert (
        bucket_step_problem(sdxl, {"enable_bucket": True, "bucket_reso_steps": 64})
        == ""
    )
    assert (
        bucket_step_problem(sdxl, {"enable_bucket": False, "bucket_reso_steps": 1})
        == ""
    )
    assert (
        bucket_step_problem(
            "missing.py", {"enable_bucket": True, "bucket_reso_steps": 1}
        )
        == ""
    )
