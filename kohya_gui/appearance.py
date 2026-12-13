"""Appearance settings: colour scheme, accent colour, corners and text size.

Applied in the browser by assets/js/appearance.js, which overrides the Gradio
theme's CSS variables (the `--primary-*` palette and the `--radius-*` scale), so a
change shows at once without a restart. The choice is saved in config.toml under
[settings] and injected into the page head on the next start.
"""

import json

import gradio as gr

from .class_gui_config import KohyaSSGUIConfig
from .custom_logging import setup_logging

log = setup_logging()

SCHEMES = ["System", "Light", "Dark"]
ACCENTS = [
    "Orange",
    "Amber",
    "Red",
    "Rose",
    "Pink",
    "Fuchsia",
    "Purple",
    "Violet",
    "Indigo",
    "Blue",
    "Sky",
    "Cyan",
    "Teal",
    "Emerald",
    "Green",
    "Lime",
    "Slate",
]
# --radius-xxs .. --radius-xxl for each choice ("Rounded" is Gradio's own scale)
CORNERS = {
    "Square": [0, 0, 0, 0, 0, 0, 0],
    "Slightly rounded": [1, 2, 3, 4, 6, 8, 10],
    "Rounded": [1, 2, 4, 6, 8, 12, 22],
    "Very rounded": [2, 4, 8, 12, 16, 22, 30],
}
TEXT_SIZES = {"Small": 0.92, "Normal": 1.0, "Large": 1.1}
DEFAULTS = {
    "color_scheme": "System",
    "accent": "Orange",
    "corners": "Square",
    "text_size": "Normal",
}
_SHADES = ["50", "100", "200", "300", "400", "500", "600", "700", "800", "900", "950"]


def palettes() -> dict:
    """Accent name -> {"50": "#...", ..., "950": "#..."} from Gradio's own palettes."""
    out = {}
    for name in ACCENTS:
        color = getattr(gr.themes.colors, name.lower())
        out[name] = {shade: getattr(color, f"c{shade}") for shade in _SHADES}
    return out


def current(config: KohyaSSGUIConfig) -> dict:
    values = {}
    for key, default in DEFAULTS.items():
        try:
            value = config.get(f"settings.{key}", default)
        except Exception:
            value = default
        values[key] = value
    return values


def head_html(config: KohyaSSGUIConfig) -> str:
    """Script tags for the page head: the saved settings, the palettes and the
    code that applies them."""
    with open("./assets/js/appearance.js", encoding="utf-8") as f:
        script = f.read()
    data = {
        "settings": current(config),
        "palettes": palettes(),
        "corners": CORNERS,
        "textSizes": TEXT_SIZES,
    }
    return (
        f'<script type="text/javascript">window.KOHYA_APPEARANCE = {json.dumps(data)};</script>'
        f'<script type="text/javascript">{script}</script>'
    )


def _save(config: KohyaSSGUIConfig, config_file_path: str, key: str, value):
    if value is None:
        return
    config.config.setdefault("settings", {})[key] = value
    try:
        config.save_config(config.config, config_file_path)
    except Exception as error:
        log.warning(f"Could not save the {key} setting: {error}")


def appearance_settings(config: KohyaSSGUIConfig, config_file_path: str):
    """The Appearance group of the Settings tab."""
    saved = current(config)
    with gr.Group():
        gr.Markdown(
            "### Appearance\nChanges apply at once and are saved in config.toml."
        )
        with gr.Row():
            scheme = gr.Radio(
                SCHEMES,
                value=saved["color_scheme"],
                label="Colour scheme",
                info="System follows the light or dark setting of your desktop.",
            )
            corners = gr.Radio(
                list(CORNERS),
                value=saved["corners"],
                label="Corners",
                info="How round buttons, fields and panels are.",
            )
        with gr.Row():
            accent = gr.Dropdown(
                ACCENTS,
                value=saved["accent"],
                label="Accent colour",
                info="Buttons, sliders, checkboxes, the progress bar and the Essentials edge.",
            )
            text_size = gr.Radio(
                list(TEXT_SIZES),
                value=saved["text_size"],
                label="Text size",
            )
    # The page is built once; a later visit gets the values saved since then.
    # Setting them fires .change below, which applies them in the browser.
    from gradio.context import get_blocks_context

    blocks = get_blocks_context()
    if blocks is not None:
        blocks.root_block.load(
            lambda: [
                current(config)[k]
                for k in ("color_scheme", "accent", "corners", "text_size")
            ],
            outputs=[scheme, accent, corners, text_size],
            show_progress="hidden",
        )
    for component, key in (
        (scheme, "color_scheme"),
        (accent, "accent"),
        (corners, "corners"),
        (text_size, "text_size"),
    ):
        # Any new value (a pick, or the page-load sync above) is applied in the
        # browser; only a person's pick is saved.
        component.change(
            fn=None,
            inputs=[component],
            outputs=None,
            js=f"(v) => {{ window.kohyaSetAppearance && window.kohyaSetAppearance({json.dumps(key)}, v); return []; }}",
        )
        component.input(
            fn=lambda value, key=key: _save(config, config_file_path, key, value),
            inputs=[component],
            outputs=[],
            show_progress="hidden",
        )
