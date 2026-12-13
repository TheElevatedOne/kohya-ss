// Applies the Appearance settings (kohya_gui/appearance.py): colour scheme,
// accent colour, corners and text size. The Gradio theme is built from CSS
// variables (--primary-50 .. --primary-950, --radius-xxs .. --radius-xxl), so
// overriding them in one <style> recolours and reshapes the whole page.
(function () {
    const data = window.KOHYA_APPEARANCE || { settings: {}, palettes: {}, corners: {}, textSizes: {} };
    // config.toml's values as of the GUI's start, then this browser's later
    // changes (the page head is built once, at start).
    const STORE = "kohya-appearance";
    let stored = {};
    try {
        stored = JSON.parse(localStorage.getItem(STORE) || "{}");
    } catch (e) {}
    const settings = Object.assign({}, data.settings, stored);
    const RADII = ["xxs", "xs", "sm", "md", "lg", "xl", "xxl"];
    const SHADES = ["50", "100", "200", "300", "400", "500", "600", "700", "800", "900", "950"];
    const darkQuery = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;

    function wantsDark() {
        if (settings.color_scheme === "Dark") return true;
        if (settings.color_scheme === "Light") return false;
        return !!(darkQuery && darkQuery.matches);
    }

    function applyScheme() {
        const dark = wantsDark();
        // Gradio puts .dark on <body>; keep <html> in step for :root.dark rules.
        for (const el of [document.documentElement, document.body]) {
            if (el && el.classList.contains("dark") !== dark) el.classList.toggle("dark", dark);
        }
    }

    function css() {
        const vars = [];
        const palette = data.palettes[settings.accent];
        if (palette) {
            for (const shade of SHADES) vars.push(`--primary-${shade}: ${palette[shade]} !important;`);
        }
        const radii = data.corners[settings.corners];
        if (radii) {
            RADII.forEach((name, i) => vars.push(`--radius-${name}: ${radii[i]}px !important;`));
        }
        const scale = data.textSizes[settings.text_size] || 1;
        let out = `:root, :root.dark, :root .dark, body, .gradio-container { ${vars.join(" ")} }`;
        if (scale !== 1) out += ` .gradio-container { zoom: ${scale}; }`;
        return out;
    }

    function apply() {
        let style = document.getElementById("kohya-appearance");
        if (!style) {
            style = document.createElement("style");
            style.id = "kohya-appearance";
            (document.head || document.documentElement).appendChild(style);
        }
        // last in <head>, after the theme's own stylesheet
        if (style.parentNode && style !== style.parentNode.lastElementChild) style.parentNode.appendChild(style);
        style.textContent = css();
        if (document.body) applyScheme();
    }

    window.kohyaSetAppearance = function (key, value) {
        settings[key] = value;
        stored[key] = value;
        try {
            localStorage.setItem(STORE, JSON.stringify(stored));
        } catch (e) {}
        apply();
    };

    // Gradio sets the scheme itself while it starts: put ours back whenever
    // the class changes, and when the desktop switches between light and dark.
    function watchBody() {
        applyScheme();
        new MutationObserver(function () {
            if (document.body.classList.contains("dark") !== wantsDark()) applyScheme();
        }).observe(document.body, { attributes: true, attributeFilter: ["class"] });
        apply();
    }
    if (darkQuery && darkQuery.addEventListener) darkQuery.addEventListener("change", applyScheme);
    apply();
    if (document.body) watchBody();
    else document.addEventListener("DOMContentLoaded", watchBody);
})();
