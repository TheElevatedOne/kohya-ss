"""The txt2img-style sample settings become sd-scripts prompt lines."""

from kohya_gui_v2.sample_prompt_fields import (
    compose_sample_prompts,
    with_composed_prompts,
)

BASE = {
    "sample_prompt_text": "a cat\n\n a dog --w 1 ",
    "sample_negative_prompt": "blurry",
    "sample_method": "DPM++ 2M",
    "sample_schedule": "Karras",
    "sample_steps": 30,
    "sample_cfg_scale": 6.5,
    "sample_width": 0,
    "sample_height": 768,
    "sample_seed": 42,
    "sample_images_per_prompt": 2,
    "sample_guidance": 0,
    "sample_flow_shift": 0,
    "resolution": "1024,1024",
}


def test_every_setting_becomes_a_flag():
    lines = compose_sample_prompts(BASE)
    assert lines == [
        "a cat --n blurry --w 1024 --h 768 --s 30 --l 6.5 --ss dpmsolver++:karras --d 42",
        "a cat --n blurry --w 1024 --h 768 --s 30 --l 6.5 --ss dpmsolver++:karras --d 43",
        # a typed "--" cannot start a flag
        "a dog -w 1 --n blurry --w 1024 --h 768 --s 30 --l 6.5 --ss dpmsolver++:karras --d 42",
        "a dog -w 1 --n blurry --w 1024 --h 768 --s 30 --l 6.5 --ss dpmsolver++:karras --d 43",
    ]


def test_random_seed_automatic_schedule_and_flux_flags():
    values = dict(
        BASE,
        sample_prompt_text="a cat",
        sample_seed=-1,
        sample_images_per_prompt=1,
        sample_schedule="Automatic",
        sample_method="Euler a",
        sample_negative_prompt="",
        sample_guidance=3.5,
        sample_flow_shift=3,
    )
    assert compose_sample_prompts(values) == [
        "a cat --w 1024 --h 768 --s 30 --l 6.5 --ss euler_a --g 3.5 --fs 3"
    ]


def test_extra_lines_follow_and_nothing_changes_without_a_prompt(tmp_path):
    values = dict(BASE, sample_images_per_prompt=1, sample_prompt_text="a cat")
    values["sample_prompts"] = "raw line --w 64"
    out = with_composed_prompts(values)["sample_prompts"].splitlines()
    assert out[0].startswith("a cat ") and out[1] == "raw line --w 64"
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("from file\n")
    out = with_composed_prompts(dict(values, sample_prompts=str(prompt_file)))
    assert out["sample_prompts"].splitlines()[1] == "from file"
    empty = dict(BASE, sample_prompt_text="  ")
    assert with_composed_prompts(empty) is empty
