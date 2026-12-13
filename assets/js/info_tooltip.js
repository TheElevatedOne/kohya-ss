// Positions revealed `info=` hint text as a viewport-fixed tooltip anchored
// to its field, so hovering/focusing one field never grows in place and
// pushes down neighboring rows. See the comment above the matching CSS rule
// in assets/style.css for why this needs to be `position: fixed` computed
// in JS rather than pure CSS `position: absolute` (Accordion overflow:hidden
// clips absolutely-positioned descendants too).
//
// Mouse: shown after a short pause anywhere over the field, its value
// included; a click or a key press hides it. Keyboard: shown when the field's
// name takes focus, not its input, so typing never sits under a tooltip.
(function () {
    const VISIBLE_CLASS = "info-tooltip-visible";
    const BLOCK_SELECTOR = ".block";
    // Textbox/Number/Slider/Radio and Dropdown both render the field name
    // in a span carrying this testid (Gradio's naming is misleading here --
    // it's the title text, not the info paragraph). Checkbox has no such
    // span; its own <label> (checkbox + text) doubles as the field name.
    const NAME_SELECTOR = '[data-testid="block-info"], label';

    // Gradio 6 exposes a stable `.info-text` class on the info div for all
    // three field shapes (Dropdown, Textbox/label-as-block, Checkbox), so
    // this is a one-line lookup instead of the Gradio 5 version-hashed
    // `.svelte-*` fallback chain.
    function getInfoDiv(block) {
        return block.querySelector(".info-text");
    }

    function resolveFromName(target) {
        const nameEl = target.closest(NAME_SELECTOR);
        if (!nameEl) return null;
        const block = nameEl.closest(BLOCK_SELECTOR);
        if (!block) return null;
        const infoDiv = getInfoDiv(block);
        if (!infoDiv) return null;
        // A bare <label> match only counts as the field name when it has no
        // dedicated block-info title span of its own (the Checkbox case);
        // otherwise this would fire while hovering the input control area
        // that a label-wrapped field's <label> also happens to contain.
        if (nameEl.matches("label") && nameEl.querySelector('[data-testid="block-info"]')) {
            return null;
        }
        return { anchorEl: nameEl, infoDiv };
    }

    function showTooltip(anchorEl, infoDiv) {
        // Settings tab toggle; window.KOHYA_INFO_TOOLTIP_ENABLED is set from
        // config.toml on page load and live-updated by the checkbox's own
        // js= handler, so this stays in sync without a page reload.
        if (window.KOHYA_INFO_TOOLTIP_ENABLED === false) return;
        const rect = anchorEl.getBoundingClientRect();
        // Anchored by `bottom` (distance from the viewport's bottom edge up
        // to the name's top) rather than `top`, so the tooltip renders
        // above the field name without needing to know its own rendered
        // height up front.
        infoDiv.style.top = "auto";
        infoDiv.style.bottom = window.innerHeight - rect.top + 4 + "px";
        infoDiv.style.left = rect.left + "px";
        infoDiv.classList.add(VISIBLE_CLASS);
    }

    function hideTooltip(infoDiv) {
        infoDiv.classList.remove(VISIBLE_CLASS);
    }

    // Mouse: anywhere over the field (its name or its value), after a short
    // pause so sweeping the pointer across the form does not flash tooltips.
    // Pressing a key or clicking into the field hides it again.
    const HOVER_DELAY_MS = 350;
    let hoverTimer = null;
    let hovered = null;

    function resolveFromField(target) {
        let block = target.closest && target.closest(BLOCK_SELECTOR);
        while (block) {
            const infoDiv = getInfoDiv(block);
            // the block's own hint, not one of a nested field's
            if (infoDiv && infoDiv.closest(BLOCK_SELECTOR) === block) {
                const anchorEl =
                    block.querySelector('[data-testid="block-info"]') ||
                    block.querySelector("label") ||
                    block;
                return { block, anchorEl, infoDiv };
            }
            block = block.parentElement && block.parentElement.closest(BLOCK_SELECTOR);
        }
        return null;
    }

    function clearHover() {
        clearTimeout(hoverTimer);
        hoverTimer = null;
        if (hovered) hideTooltip(hovered.infoDiv);
        hovered = null;
    }

    document.addEventListener(
        "mouseover",
        function (e) {
            const resolved = resolveFromField(e.target);
            if (hovered && resolved && resolved.block === hovered.block) return;
            clearHover();
            if (!resolved) return;
            hovered = resolved;
            hoverTimer = setTimeout(function () {
                showTooltip(resolved.anchorEl, resolved.infoDiv);
            }, HOVER_DELAY_MS);
        },
        true
    );
    document.addEventListener(
        "mouseout",
        function (e) {
            if (hovered && !hovered.block.contains(e.relatedTarget)) clearHover();
        },
        true
    );
    document.addEventListener("mousedown", clearHover, true);
    document.addEventListener("keydown", clearHover, true);
    document.addEventListener("scroll", clearHover, true);
    document.addEventListener(
        "focusin",
        function (e) {
            const resolved = resolveFromName(e.target);
            if (resolved) showTooltip(resolved.anchorEl, resolved.infoDiv);
        },
        true
    );
    document.addEventListener(
        "focusout",
        function (e) {
            const resolved = resolveFromName(e.target);
            if (resolved && !resolved.anchorEl.contains(e.relatedTarget)) {
                hideTooltip(resolved.infoDiv);
            }
        },
        true
    );
})();
