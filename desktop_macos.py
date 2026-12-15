"""AppKit commands for the document window. All UI operations run on the main thread."""

from __future__ import annotations

import json
import logging
import threading
import urllib.request
from pathlib import Path
from typing import Any

import AppKit as A
import objc
from Foundation import NSURL, NSBundle, NSNotificationCenter
from PyObjCTools import AppHelper

from desktop_dialogs import MEDIA_EXTENSIONS, SUBTITLE_EXTENSIONS

log = logging.getLogger(__name__)
host: Any = None
preferences: Any = None
controller: Any = None
base_url = ""
connected = False
pending: list[str] = []
tabs = {"general", "llm", "asr", "models", "subtitle", "files"}
formats = (*SUBTITLE_EXTENSIONS, *MEDIA_EXTENSIONS, "m4v", "aac", "ogg", "opus", "aiff")
releases = "https://github.com/henry1786580051-lang/SubForge/releases/latest"


def prepare(url, api):
    """Install the open-file delegate before the first Apple event arrives."""
    global base_url
    from webview.platforms.cocoa import BrowserView

    base_url = url

    class SubForgeApplicationDelegate(BrowserView.AppDelegate):
        def application_openFiles_(self, application, paths):
            accepted = len(paths) == 1 and open_path(paths[0])
            application.replyToOpenOrPrint_(0 if accepted else 2)

        def application_openFile_(self, application, path):
            return open_path(path)

    BrowserView._shared_app_delegate = SubForgeApplicationDelegate.alloc().init()


def send(event, detail=None):
    if host:
        host.sendEvent(event, detail)


def ready():
    def deliver():
        global connected
        connected = True
        if not host:
            return
        for filename in pending:
            send("subforge:file", filename)
        pending.clear()

    AppHelper.callAfter(deliver)


def open_path(raw):
    """Only called from Finder, the native drop target or a recent-document item."""
    from app.security import grant_path

    path = Path(str(raw))
    if path.suffix.lower().lstrip(".") not in formats or not path.is_file():
        if host:
            send("subforge:error", "找不到文件或格式暂不支持，请重新选择。")
        return False
    filename = str(grant_path(path))
    if connected and host:
        host.window.makeKeyAndOrderFront_(None)
        send("subforge:file", filename)
    elif filename not in pending:
        pending.append(filename)
    return True


def drop_path(sender):
    urls = (
        sender.draggingPasteboard().readObjectsForClasses_options_(
            [NSURL], {A.NSPasteboardURLReadingFileURLsOnlyKey: True}
        )
        or []
    )
    return urls[0].path() if len(urls) == 1 and urls[0].isFileURL() else None


def remember(path):
    from app.api.files import UPLOAD_ROOT
    from app.security import validate_path

    try:
        file = validate_path(path)
        if (
            file.is_file()
            and file.suffix.lower().lstrip(".") in formats
            and not file.is_relative_to(UPLOAD_ROOT.resolve())
        ):
            AppHelper.callAfter(_note_recent, str(file))
    except (OSError, ValueError):
        pass


def _note_recent(path):
    url = NSURL.fileURLWithPath_(path)
    A.NSDocumentController.sharedDocumentController().noteNewRecentDocumentURL_(url)
    if host:
        host.window.setRepresentedURL_(url)


def _present(create):
    """Wait on the JS bridge worker, never in AppKit's event loop."""
    finished = threading.Event()
    result = []

    def run():
        def done(value):
            result.append(value)
            finished.set()

        try:
            if not host or host.window.attachedSheet():
                done(None)
                return
            create(host.window, done)
        except Exception:
            log.exception("Unable to create sheet")
            done(None)

    AppHelper.callAfter(run)
    finished.wait()
    return result[0]


def show_error(message):
    def present(window, done):
        alert = A.NSAlert.new()
        alert.setMessageText_("无法保存字幕")
        alert.setInformativeText_(str(message)[:600])
        alert.addButtonWithTitle_("好")
        alert.beginSheetModalForWindow_completionHandler_(window, lambda result: done(True))

    return bool(_present(present))


def ask(action, title):
    def present(window, done):
        alert = A.NSAlert.new()
        if action == "task":
            text, hint = "要停止任务并退出吗？", "当前处理尚未结束，未生成的结果将无法保留。"
            buttons = [("继续处理", "cancel"), ("停止并退出", "discard")]
        elif action == "recover":
            text, hint = (
                f"恢复“{title}”的修改？",
                "检测到上次未保存的编辑。恢复稿会单独打开，首次保存时可以选择位置。",
            )
            buttons = [("恢复", "restore"), ("稍后", "cancel"), ("删除恢复稿", "discard")]
        else:
            text = f"保存对“{title}”的修改？"
            hint = "如果不保存，关闭当前文稿后将丢失所做的修改。"
            buttons = [("保存", "save"), ("取消", "cancel"), ("不保存", "discard")]
        alert.setMessageText_(text)
        alert.setInformativeText_(hint)
        for label, key in buttons:
            button = alert.addButtonWithTitle_(label)
            if key == "cancel" and action != "task":
                button.setKeyEquivalent_("\x1b")
            if key == "discard" and hasattr(button, "setHasDestructiveAction_"):
                button.setHasDestructiveAction_(True)

        def complete(response):
            idx = int(response) - 1000
            done(buttons[idx][1] if 0 <= idx < len(buttons) else "cancel")

        alert.beginSheetModalForWindow_completionHandler_(window, complete)

    return _present(present) or "cancel"


def save_panel(name):
    def present(window, done):
        panel = A.NSSavePanel.savePanel()
        panel.setAllowedFileTypes_(list(SUBTITLE_EXTENSIONS))
        panel.setCanCreateDirectories_(True)
        panel.setNameFieldStringValue_(name)
        panel.setExtensionHidden_(False)
        panel.beginSheetModalForWindow_completionHandler_(
            window,
            lambda result: done(str(panel.URL().path()) if result == A.NSModalResponseOK else None),
        )

    return _present(present)


def request_close(api):
    def query():
        if not host:
            api.finish_close(True)
            return
        if host.window.attachedSheet():
            api.finish_close(False)
            return

        # Resolve the JS promise on AppKit's side. Closing from a bridge method
        # can destroy WKWebView before pywebview has posted its reply.
        import WebKit

        def result(value, error):
            if error:
                log.warning("Could not confirm document closure: %s", error)
                api.finish_close(False)
            else:
                api.finish_close(bool(value))

        if hasattr(
            host.webview, "callAsyncJavaScript_arguments_inFrame_inContentWorld_completionHandler_"
        ):
            host.webview.callAsyncJavaScript_arguments_inFrame_inContentWorld_completionHandler_(
                "return window.__subforgeConfirmClose ? await window.__subforgeConfirmClose() : true;",
                {},
                None,
                WebKit.WKContentWorld.pageWorld(),
                result,
            )
        else:
            host.webview.evaluateJavaScript_completionHandler_(
                "window.dispatchEvent(new Event('subforge:close'))", None
            )

    AppHelper.callAfter(query)


def close_main():
    def run():
        if preferences and preferences.native:
            preferences.native.close()
        if host:
            host.window.performClose_(None)
        else:
            import webview

            webview.windows[0].destroy()

    AppHelper.callLater(0.1, run)


def palette(window):
    def css(color):
        appearance = window.effectiveAppearance()
        values = []

        def resolve():
            rgb = color.colorUsingColorSpace_(A.NSColorSpace.sRGBColorSpace())
            if rgb:
                values.extend([rgb.redComponent(), rgb.greenComponent(), rgb.blueComponent()])

        appearance.performAsCurrentDrawingAppearance_(resolve)
        return (
            "#" + "".join(f"{max(0, min(255, round(x * 255))):02x}" for x in values)
            if values
            else None
        )

    return {
        "accent": css(A.NSColor.controlAccentColor()),
        "canvas": css(A.NSColor.windowBackgroundColor()),
        "dark": window.effectiveAppearance().bestMatchFromAppearancesWithNames_(
            [A.NSAppearanceNameAqua, A.NSAppearanceNameDarkAqua]
        )
        == A.NSAppearanceNameDarkAqua,
    }


def accent_foreground(capabilities):
    """Choose a contrasting label for the accent-filled native toolbar action."""
    color = capabilities.get("accent") or "#0064d0"
    channels = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in channels]
    luminance = sum(c * w for c, w in zip(linear, (0.2126, 0.7152, 0.0722)))
    return A.NSColor.blackColor() if luminance > 0.179 else A.NSColor.whiteColor()


def update_palette():
    if not host:
        return
    host.capabilities.update(palette(host.window))
    host.sidebar_host.setNeedsDisplay_(True)
    host.capabilities["inactive"] = not host.window.isKeyWindow()
    host.sidebar_host.select(host.sidebar_host.selected)
    send("subforge:desktop", host.capabilities)
    if preferences and preferences.native:
        preferences.native.setAppearance_(host.window.appearance())
        props = {**host.capabilities, "inactive": not preferences.native.isKeyWindow()}
        script = (
            "window.dispatchEvent(new CustomEvent('subforge:desktop',{detail:"
            + json.dumps(props)
            + "}))"
        )
        view = preferences.native.contentView()
        if hasattr(view, "evaluateJavaScript_completionHandler_"):
            view.evaluateJavaScript_completionHandler_(script, None)


_preferences_lock = threading.Lock()


def show_preferences(tab="general"):
    if not base_url or not host:
        return False
    if threading.current_thread() is threading.main_thread():
        threading.Thread(target=show_preferences, args=(tab,), daemon=True).start()
        return True
    with _preferences_lock:
        return _show_preferences(tab)


def _show_preferences(tab):
    global preferences
    import webview

    if not base_url or not host:
        return False
    tab = tab if tab in tabs else "general"
    if preferences:

        def activate():
            if preferences and preferences.native:
                preferences.native.makeKeyAndOrderFront_(None)
                if tab in tabs:
                    preferences.native.contentView().evaluateJavaScript_completionHandler_(
                        "window.dispatchEvent(new CustomEvent('subforge:tab',{detail:"
                        + json.dumps(tab)
                        + "}))",
                        None,
                    )

        AppHelper.callAfter(activate)
        return True

    def closed():
        global preferences
        preferences = None
        AppHelper.callAfter(send, "subforge:preferences", None)

    def opened():
        AppHelper.callAfter(update_palette)

    preferences = webview.create_window(
        "设置",
        base_url + "/?preferences=" + tab,
        width=852,
        height=740,
        min_size=(670, 510),
        text_select=True,
        js_api=Preferences(),
    )
    preferences.events.closed += closed
    preferences.events.loaded += opened
    return True


class Preferences:
    def preferences_changed(self, appearance):
        if appearance in ("system", "dark", "light", "config"):
            AppHelper.callAfter(send, "subforge:preferences", appearance)

    def close_preferences(self, logs=False):
        def run():
            if preferences and preferences.native:
                preferences.native.performClose_(None)
            if logs:
                send("subforge:command", "navigate:llm-logs")

        # Let pywebview complete the close_preferences callback first.
        AppHelper.callLater(0.15, run)

    def get_desktop_state(self):
        return dict(host.capabilities) if host else {}

    def open_logs_folder(self):
        from launcher import Api

        return Api().open_logs_folder()


def _update_available():
    from packaging.version import Version

    current = NSBundle.mainBundle().objectForInfoDictionaryKey_("CFBundleShortVersionString")
    try:
        with urllib.request.urlopen(
            "https://api.github.com/repos/henry1786580051-lang/SubForge/releases/latest", timeout=8
        ) as response:
            latest = Version(json.load(response)["tag_name"].lstrip("v"))
        text = f"新版本 {latest} 已发布" if latest > Version(str(current)) else "已是最新版本"
    except Exception:
        text = "暂时无法检查更新"

    def display():
        alert = A.NSAlert.new()
        alert.setMessageText_(text)
        alert.setInformativeText_(
            f"当前版本为 {current or '开发版'}。可在 GitHub 发布页查看版本历史。"
        )
        alert.addButtonWithTitle_("完成")
        alert.addButtonWithTitle_("查看发布页")
        alert.beginSheetModalForWindow_completionHandler_(
            host.window,
            lambda result: A.NSWorkspace.sharedWorkspace().openURL_(NSURL.URLWithString_(releases))
            if result == 1001
            else None,
        )

    AppHelper.callAfter(display)


class StudioMenuTarget(A.NSObject):
    state: dict[str, Any]

    def changed_(self, note):
        AppHelper.callAfter(update_palette)

    def invoke_(self, item):
        cmd = item.representedObject()
        if cmd == "recent":
            open_path(self.paths[item.tag()])
        elif cmd == "clear":
            A.NSDocumentController.sharedDocumentController().clearRecentDocuments_(None)
        elif cmd == "update":
            threading.Thread(target=_update_available, daemon=True).start()
        elif cmd == "settings":
            if not show_preferences():
                send("subforge:command", "navigate:settings")
        elif cmd in ("undo", "redo") and (self.state.get("text_input") or self.inPreferences()):
            action = cmd + ":"
            A.NSApplication.sharedApplication().sendAction_to_from_(action, None, self)
        else:
            if cmd == "navigate:llm-logs":
                host.window.makeKeyAndOrderFront_(None)
            send("subforge:command", cmd)

    @objc.python_method
    def inPreferences(self):
        return bool(preferences and preferences.native and preferences.native.isKeyWindow())

    def validateMenuItem_(self, item):
        cmd, s = item.representedObject(), self.state
        if cmd in ("settings", "update", "help", "navigate:llm-logs"):
            return True
        if self.inPreferences():
            return cmd in ("undo", "redo")
        if host.window.attachedSheet():
            return False
        if cmd in ("save", "save-as"):
            return bool(s.get("can_save") and (cmd == "save-as" or s.get("modified")))
        if cmd in ("undo", "redo"):
            return bool(s.get("text_input") or s.get("can_" + cmd))
        if cmd in ("merge", "delete", "translate-all"):
            return bool(s.get("can_export") and (cmd != "merge" or s.get("can_merge")))
        if cmd in ("export", "split", "translate", "review", "find", "jump", "replace", "listen"):
            return bool(s.get("can_export"))
        if cmd == "edit":
            return bool(s.get("can_export"))
        if cmd == "cancel":
            return bool(s.get("running"))
        if cmd == "inspector":
            return bool(s.get("can_inspect"))
        if cmd == "compact":
            item.setState_(1 if s.get("compact") else 0)
        return True

    def menuNeedsUpdate_(self, menu):
        menu.removeAllItems()
        self.paths = [
            str(url.path())
            for url in A.NSDocumentController.sharedDocumentController().recentDocumentURLs()
            if url.isFileURL() and url.path()
        ][:15]
        names = [Path(p).name for p in self.paths]
        for i, path in enumerate(self.paths):
            name = names[i]
            title = name if names.count(name) == 1 else name + " — " + Path(path).parent.name
            obj = self.item(menu, title, "recent")
            obj.setToolTip_(path)
            obj.setTag_(i)
        if self.paths:
            menu.addItem_(A.NSMenuItem.separatorItem())
            self.item(menu, "清除菜单", "clear")
        else:
            menu.addItemWithTitle_action_keyEquivalent_("没有最近打开的文件", None, "").setEnabled_(
                False
            )

    @objc.python_method
    def item(self, menu, title, cmd, key="", flags=0, index=None):
        entry = A.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, "invoke:", key)
        entry.setTarget_(self)
        entry.setRepresentedObject_(cmd)
        if key:
            entry.setKeyEquivalentModifierMask_(A.NSEventModifierFlagCommand | flags)
        if index is None:
            menu.addItem_(entry)
        else:
            menu.insertItem_atIndex_(entry, index)
        return entry

    @objc.python_method
    def install(self):
        app = A.NSApplication.sharedApplication()
        bar = app.mainMenu() or A.NSMenu.new()

        def submenu(title, parent=bar):
            menu = A.NSMenu.alloc().initWithTitle_(title)
            item = parent.addItemWithTitle_action_keyEquivalent_(title, None, "")
            item.setSubmenu_(menu)
            return menu

        def sep(menu):
            menu.addItem_(A.NSMenuItem.separatorItem())

        if not bar.numberOfItems():
            main = submenu("SubForge")
            main.addItemWithTitle_action_keyEquivalent_(
                "关于 SubForge", "orderFrontStandardAboutPanel:", ""
            )
            sep(main)
            main.addItemWithTitle_action_keyEquivalent_("退出 SubForge", "terminate:", "q")
        else:
            main = bar.itemAtIndex_(0).submenu()
            while bar.numberOfItems() > 1:
                bar.removeItemAtIndex_(1)
        self.item(main, "检查更新…", "update", index=1)
        self.item(main, "设置…", "settings", ",", index=2)
        shift = A.NSEventModifierFlagShift
        option = A.NSEventModifierFlagOption
        file = submenu("文件")
        self.item(file, "打开…", "import", "o")
        recent = submenu("打开最近使用", file)
        recent.setDelegate_(self)
        sep(file)
        file.addItemWithTitle_action_keyEquivalent_("关闭窗口", "performClose:", "w")
        self.item(file, "保存", "save", "s")
        self.item(file, "另存为…", "save-as", "s", shift)
        self.item(file, "导出字幕…", "export", "e", shift)
        edit = submenu("编辑")
        self.item(edit, "撤销", "undo", "z")
        self.item(edit, "重做", "redo", "z", shift)
        sep(edit)
        for title, action, key in [
            ("剪切", "cut:", "x"),
            ("复制", "copy:", "c"),
            ("粘贴", "paste:", "v"),
            ("全选", "selectAll:", "a"),
        ]:
            edit.addItemWithTitle_action_keyEquivalent_(title, action, key)
        sep(edit)
        self.item(edit, "查找…", "find", "f")
        self.item(edit, "查找与替换…", "replace", "f", option)
        self.item(edit, "跳到字幕…", "jump", "j")
        self.item(edit, "合并所选字幕", "merge", "m", shift)
        sub = submenu("字幕")
        self.item(sub, "导入素材", "navigate:import", "1")
        self.item(sub, "语音转录…", "navigate:transcribe", "2")
        self.item(sub, "字幕工作区", "navigate:subtitle", "3")
        sep(sub)
        self.item(sub, "断句…", "split")
        self.item(sub, "翻译…", "translate")
        self.item(sub, "审校…", "review")
        sep(sub)
        self.item(sub, "回听或停止", "listen", "l")
        self.item(sub, "取消任务", "cancel")
        view = submenu("显示")
        self.item(view, "显示或隐藏侧边栏", "sidebar", "s", A.NSEventModifierFlagControl)
        self.item(view, "显示或隐藏检查器", "inspector", "i", option)
        self.item(view, "紧凑行距", "compact")
        sep(view)
        entry = view.addItemWithTitle_action_keyEquivalent_("切换全屏幕", "toggleFullScreen:", "f")
        entry.setKeyEquivalentModifierMask_(
            A.NSEventModifierFlagCommand | A.NSEventModifierFlagControl
        )
        windows = submenu("窗口")
        for name, selector, shortcut in [
            ("最小化", "performMiniaturize:", "m"),
            ("缩放", "performZoom:", ""),
            ("全部移到前面", "arrangeInFront:", ""),
        ]:
            windows.addItemWithTitle_action_keyEquivalent_(name, selector, shortcut)
        app.setWindowsMenu_(windows)
        help_menu = submenu("帮助")
        self.item(help_menu, "键盘快捷键", "help", "/", shift)
        self.item(help_menu, "诊断日志", "navigate:llm-logs")
        app.setHelpMenu_(help_menu)
        app.setMainMenu_(bar)


def context_menu():
    if not host or not controller:
        return
    menu = A.NSMenu.new()
    for title, command, symbol in [
        ("回听或停止", "listen", "headphones"),
        ("编辑原文", "edit", "pencil"),
        ("合并所选字幕", "merge", "arrow.triangle.merge"),
        ("翻译全部字幕…", "translate", "character.bubble"),
        ("删除所选字幕", "delete", "trash"),
    ]:
        entry = controller.item(menu, title, command)
        entry.setImage_(
            A.NSImage.imageWithSystemSymbolName_accessibilityDescription_(symbol, title)
        )
    menu.popUpMenuPositioningItem_atLocation_inView_(None, A.NSEvent.mouseLocation(), None)


def install(chrome):
    global host, controller
    host = chrome
    controller = StudioMenuTarget.new()
    controller.state = {}
    controller.install()
    center = NSNotificationCenter.defaultCenter()
    for event in (
        A.NSSystemColorsDidChangeNotification,
        A.NSWindowDidBecomeKeyNotification,
        A.NSWindowDidResignKeyNotification,
        "NSApplicationDidChangeEffectiveAppearanceNotification",
    ):
        center.addObserver_selector_name_object_(controller, "changed:", event, None)
    chrome.capabilities.update({"commands": True, "preferences": bool(base_url)})
    if connected:
        ready()
    update_palette()


def update_state(data):
    if not host or not controller:
        return
    controller.state = data
    host.window.setDocumentEdited_(data["modified"])
    if not data["can_save"] and not data["running"]:
        host.window.setRepresentedURL_(None)
    if preferences and preferences.native:
        preferences.native.setAppearance_(host.window.appearance())
    if palette(host.window)["dark"] != host.capabilities.get("dark"):
        update_palette()
    tile = A.NSApplication.sharedApplication().dockTile()
    if not data["running"]:
        if tile.badgeLabel():
            tile.setBadgeLabel_(None)
        return
    tile.setBadgeLabel_(f"{data['progress']}%")
