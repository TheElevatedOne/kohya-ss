// Puts the training state in the browser tab title ("42% Training - Kohya_ss
// GUI"), so a run is visible from another tab. The status line itself is
// rendered by kohya_gui/training_status.py and refreshed by a gr.Timer.
(function () {
    let baseTitle = null;
    function update() {
        if (baseTitle === null) baseTitle = document.title;
        const active = document.querySelector(".kohya-run-status.running");
        const title = active ? active.getAttribute("data-title") : "";
        const wanted = title ? `${title} - ${baseTitle}` : baseTitle;
        if (document.title !== wanted) document.title = wanted;
    }
    setInterval(update, 1000);
})();
