"""Standalone window for the web UI (--window).

The parent side (`open_window`) runs inside the app's venv and starts this file with the
system Python, which has PyGObject + WebKit2GTK 4.1 (they are not installable in the venv
without building them). The window side (`main`) only uses the standard library and gi.

Closing the window calls `on_close` in the app (which stops the server); if the server
process dies, the window closes itself.
"""

import os
import subprocess
import sys
import threading

WINDOW_PYTHON = os.environ.get("WEBVIEW_PYTHON", "/usr/bin/python3")


def open_window(url, title, app_id, on_close):
    """Start the window process and call on_close() from a thread when it exits."""
    url = url.replace("://0.0.0.0", "://127.0.0.1")
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "PYTHONSTARTUP")
    }
    proc = subprocess.Popen(
        [
            WINDOW_PYTHON,
            "-I",
            os.path.abspath(__file__),
            url,
            title,
            app_id,
            str(os.getpid()),
        ],
        env=env,
        stdin=subprocess.DEVNULL,
    )

    def watch():
        proc.wait()
        print(f"{title} window closed, stopping the server...", flush=True)
        on_close()

    threading.Thread(target=watch, name="webview-window", daemon=True).start()
    return proc


def main():
    url, title, app_id, parent_pid = (
        sys.argv[1],
        sys.argv[2],
        sys.argv[3],
        int(sys.argv[4]),
    )

    import gi

    gi.require_version("Gtk", "3.0")
    gi.require_version("Gdk", "3.0")
    gi.require_version("WebKit2", "4.1")
    from gi.repository import Gdk, Gio, GLib, Gtk, WebKit2

    GLib.set_prgname(app_id)  # Wayland app id / WM_CLASS
    GLib.set_application_name(title)

    data_home = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    cache_home = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    manager = WebKit2.WebsiteDataManager(
        base_data_directory=os.path.join(data_home, app_id, "webview"),
        base_cache_directory=os.path.join(cache_home, app_id, "webview"),
    )
    context = WebKit2.WebContext.new_with_website_data_manager(manager)

    downloads_dir = GLib.get_user_special_dir(
        GLib.UserDirectory.DIRECTORY_DOWNLOAD
    ) or os.path.expanduser("~/Downloads")

    def on_decide_destination(download, suggested_name):
        os.makedirs(downloads_dir, exist_ok=True)
        base, ext = os.path.splitext(suggested_name or "download")
        path, n = os.path.join(downloads_dir, base + ext), 1
        while os.path.exists(path):
            path, n = os.path.join(downloads_dir, f"{base} ({n}){ext}"), n + 1
        download.set_destination(Gio.File.new_for_path(path).get_uri())
        return True

    context.connect(
        "download-started",
        lambda _ctx, download: download.connect(
            "decide-destination", on_decide_destination
        ),
    )

    view = WebKit2.WebView.new_with_context(context)
    settings = view.get_settings()
    settings.set_javascript_can_access_clipboard(True)
    settings.set_enable_developer_extras(True)

    def open_external(uri):
        if uri and not uri.startswith("about:"):
            Gio.AppInfo.launch_default_for_uri(uri, None)

    def on_decide_policy(_view, decision, decision_type):
        # links that would open a new window/tab go to the default browser
        if decision_type == WebKit2.PolicyDecisionType.NEW_WINDOW_ACTION:
            open_external(decision.get_navigation_action().get_request().get_uri())
            decision.ignore()
            return True
        return False

    view.connect("decide-policy", on_decide_policy)

    # the server can be briefly unreachable (UI restart); retry instead of leaving an error page
    retry = {"id": 0}

    def on_load_failed(_view, _event, failing_uri, error):
        if error.matches(WebKit2.NetworkError.quark(), WebKit2.NetworkError.CANCELLED):
            return False
        if not retry["id"]:

            def again():
                retry["id"] = 0
                view.load_uri(failing_uri)
                return False

            retry["id"] = GLib.timeout_add(1000, again)
        return False

    view.connect("load-failed", on_load_failed)

    window = Gtk.Window(title=title)
    window.set_decorated(False)
    window.set_default_size(1500, 950)
    window.connect("destroy", Gtk.main_quit)

    reload_button = Gtk.Button.new_from_icon_name(
        "view-refresh-symbolic", Gtk.IconSize.BUTTON
    )
    reload_button.set_label("Reload")
    reload_button.set_always_show_image(True)
    reload_button.set_tooltip_text("Reload the page (F5)")
    reload_button.connect("clicked", lambda _b: view.reload())

    bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
    bar.set_border_width(4)
    bar.pack_start(reload_button, False, False, 0)
    label = Gtk.Label(label=f"{title}  —  {url}")
    label.set_xalign(0)
    label.get_style_context().add_class("dim-label")
    bar.pack_start(label, True, True, 6)

    box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
    box.pack_start(bar, False, False, 0)
    box.pack_start(
        Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL), False, False, 0
    )
    box.pack_start(view, True, True, 0)
    window.add(box)

    def on_key(_w, event):
        ctrl = event.state & Gdk.ModifierType.CONTROL_MASK
        if event.keyval == Gdk.KEY_F5 or (
            ctrl and event.keyval in (Gdk.KEY_r, Gdk.KEY_R)
        ):
            (
                view.reload_bypass_cache()
                if ctrl and event.keyval == Gdk.KEY_F5
                else view.reload()
            )
            return True
        return False

    window.connect("key-press-event", on_key)

    def parent_alive():
        try:
            os.kill(parent_pid, 0)
        except ProcessLookupError:
            Gtk.main_quit()
            return False
        return True

    GLib.timeout_add_seconds(2, parent_alive)

    view.load_uri(url)
    window.show_all()
    Gtk.main()


if __name__ == "__main__":
    main()
