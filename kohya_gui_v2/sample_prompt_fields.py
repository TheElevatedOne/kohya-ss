"""The sample image settings, laid out like a txt2img page.

sd-scripts takes sample prompts as text lines with flags (`--n`, `--w`, `--h`,
`--s`, `--l`, `--d`, `--ss`, `--g`, `--fs`). These GUI-only fields hold the
same settings as a prompt, a negative prompt, sliders and dropdowns;
`compose_sample_prompts` turns them into those lines when a run starts, ahead
of any lines typed into "Extra prompt lines" (`sample_prompts`).

The schedule type (Karras, exponential, beta) is not an sd-scripts option: the
line carries it as `--ss <sampler>:<schedule>`, which trainer_runtime's sampling
hook turns into the scheduler's sigma setting.
"""

import os

from .fields import FieldSpec, Widget

# What the dropdown shows -> sd-scripts' sampler name
SAMPLING_METHODS = {
    "Euler a": "euler_a",
    "Euler": "euler",
    "DPM++ 2M": "dpmsolver++",
    "DPM++ 2S (single step)": "dpmsingle",
    "DPM solver": "dpmsolver",
    "DPM2": "dpm_2",
    "DPM2 a": "dpm_2_a",
    "Heun": "heun",
    "LMS": "lms",
    "DDIM": "ddim",
    "PNDM": "pndm",
}
SCHEDULE_TYPES = ["Automatic", "Karras", "Exponential", "Beta"]

# Shown first in the Samples section, in this order (tab_builder).
SAMPLES_ORDER = [
    "sample_prompt_text",
    "sample_negative_prompt",
    "sample_method",
    "sample_schedule",
    "sample_steps",
    "sample_cfg_scale",
    "sample_width",
    "sample_height",
    "sample_seed",
    "sample_images_per_prompt",
    "sample_guidance",
    "sample_flow_shift",
    "sample_every_n_epochs",
    "sample_every_n_steps",
    "sample_at_first",
    "sample_prompts",
]

# Prompt boxes with room for a few lines (builder.py)
MULTILINE_TEXT = {"sample_prompt_text", "sample_negative_prompt", "sample_prompts"}

# name -> (minimum, maximum, step) of the sliders
SAMPLE_SLIDERS = {
    "sample_steps": (1, 150, 1),
    "sample_cfg_scale": (1, 30, 0.5),
    "sample_width": (0, 2048, 64),
    "sample_height": (0, 2048, 64),
    "sample_images_per_prompt": (1, 8, 1),
    "sample_guidance": (0, 20, 0.5),
}


def sample_prompt_fields(training_type: str) -> list:
    tt = frozenset({training_type})

    def spec(name, widget, default, label, info, **extra):
        if name in SAMPLE_SLIDERS:
            extra["minimum"], extra["maximum"], extra["step"] = SAMPLE_SLIDERS[name]
        return FieldSpec(
            name=name,
            widget=widget,
            default=default,
            label=label,
            info=info,
            gui_only=True,
            group="samples",
            training_types=tt,
            **extra,
        )

    return [
        spec(
            "sample_prompt_text",
            Widget.TEXTBOX,
            "",
            "Prompt",
            "What the sample images show. One prompt per line: each line is its own set of samples with the settings below. Empty: only the extra prompt lines are used.",
        ),
        spec(
            "sample_negative_prompt",
            Widget.TEXTBOX,
            "",
            "Negative prompt",
            "What the samples should not show, for every prompt above.",
        ),
        spec(
            "sample_method",
            Widget.DROPDOWN,
            "Euler a",
            "Sampling method",
            "The sampler. Euler a and DPM++ 2M are good defaults. SD1.x, SD2.x and SDXL only: Flux, SD3, Lumina and Anima use their own flow-matching sampler.",
            choices=list(SAMPLING_METHODS),
        ),
        spec(
            "sample_schedule",
            Widget.DROPDOWN,
            "Automatic",
            "Schedule type",
            "The noise schedule. Karras often gives cleaner images at few steps. Automatic is the sampler's own; Euler a, DDIM and PNDM only have that one.",
            choices=SCHEDULE_TYPES,
        ),
        spec(
            "sample_steps",
            Widget.SLIDER,
            28,
            "Sampling steps",
            "Denoising steps per image. More is slower and usually a little sharper.",
        ),
        spec(
            "sample_cfg_scale",
            Widget.SLIDER,
            7.0,
            "CFG scale",
            "How strongly the image follows the prompt. 5 to 8 is usual; Flux ignores it (see Guidance).",
        ),
        spec(
            "sample_width",
            Widget.SLIDER,
            0,
            "Width",
            "Image width in pixels. 0 uses the training resolution.",
        ),
        spec(
            "sample_height",
            Widget.SLIDER,
            0,
            "Height",
            "Image height in pixels. 0 uses the training resolution.",
        ),
        spec(
            "sample_seed",
            Widget.NUMBER,
            -1,
            "Seed",
            "-1 for a random seed each time. A fixed seed makes the samples of every epoch comparable.",
        ),
        spec(
            "sample_images_per_prompt",
            Widget.SLIDER,
            1,
            "Images per prompt",
            "How many images each prompt makes; with a fixed seed they use seed, seed+1, ...",
        ),
        spec(
            "sample_guidance",
            Widget.SLIDER,
            0,
            "Guidance",
            "Flux and Chroma only: distilled guidance (3.5 is usual). 0 leaves the model's default.",
        ),
        spec(
            "sample_flow_shift",
            Widget.NUMBER,
            0,
            "Flow shift",
            "SD3, Flux and Lumina only: timestep shift of the flow-matching sampler. 0 leaves the model's default.",
        ),
    ]


def _number(value, default=0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _clean(text) -> str:
    """sd-scripts splits a line at " --": keep a typed "--" from starting a flag."""
    return " ".join(str(text or "").replace(" --", " -").split())


def _training_size(values: dict):
    """(width, height) from the `resolution` field ("512" or "512,768")."""
    parts = [
        p
        for p in str(values.get("resolution") or "").replace("x", ",").split(",")
        if p.strip()
    ]
    try:
        sizes = [int(float(p)) for p in parts]
    except ValueError:
        return None, None
    if not sizes:
        return None, None
    return sizes[0], sizes[-1]


def compose_sample_prompts(values: dict) -> list:
    """The prompt lines the sample settings stand for (none without a prompt)."""
    prompts = [
        _clean(line)
        for line in str(values.get("sample_prompt_text") or "").splitlines()
    ]
    prompts = [p for p in prompts if p]
    if not prompts:
        return []
    width = int(_number(values.get("sample_width")))
    height = int(_number(values.get("sample_height")))
    train_w, train_h = _training_size(values)
    width = width or train_w
    height = height or train_h
    sampler = SAMPLING_METHODS.get(
        values.get("sample_method"), values.get("sample_method")
    )
    schedule = values.get("sample_schedule") or "Automatic"
    if sampler and schedule != "Automatic":
        sampler = f"{sampler}:{schedule.lower()}"
    flags = []
    negative = _clean(values.get("sample_negative_prompt"))
    if negative:
        flags.append(f"--n {negative}")
    if width:
        flags.append(f"--w {width}")
    if height:
        flags.append(f"--h {height}")
    flags.append(f"--s {int(_number(values.get('sample_steps'), 28))}")
    flags.append(f"--l {_number(values.get('sample_cfg_scale'), 7.0):g}")
    if sampler:
        flags.append(f"--ss {sampler}")
    guidance = _number(values.get("sample_guidance"))
    if guidance > 0:
        flags.append(f"--g {guidance:g}")
    shift = _number(values.get("sample_flow_shift"))
    if shift > 0:
        flags.append(f"--fs {shift:g}")
    seed = int(_number(values.get("sample_seed"), -1))
    count = max(1, int(_number(values.get("sample_images_per_prompt"), 1)))

    lines = []
    for prompt in prompts:
        for i in range(count):
            seed_flag = [f"--d {seed + i}"] if seed >= 0 else []
            lines.append(" ".join([prompt] + flags + seed_flag))
    return lines


def with_composed_prompts(values: dict) -> dict:
    """`values` with `sample_prompts` = the composed lines, then the extra lines
    (an opened run TOML's prompt file path is read, not dropped)."""
    lines = compose_sample_prompts(values)
    if not lines:
        return values
    extra = str(values.get("sample_prompts") or "").strip()
    if extra and os.path.isfile(extra):
        with open(extra, encoding="utf-8") as f:
            extra = f.read().strip()
    return {**values, "sample_prompts": "\n".join(lines + ([extra] if extra else []))}
