"""Native document operations. No destination paths are accepted from web content."""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
from pathlib import Path
from uuid import uuid4

from desktop_dialogs import SUBTITLE_EXTENSIONS

log = logging.getLogger(__name__)


class DraftJournal:
    """One private, atomically replaced snapshot per editing process."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.path = directory / f"draft-{os.getpid()}-{uuid4().hex}.json"
        self.lock = threading.RLock()
        self.generation = -1

    def write(self, generation: int, title: str, rows: list | None) -> bool:
        from subforge.core.utils.atomic_write import atomic_write_text

        with self.lock:
            if generation <= self.generation:
                return False
            if rows is None:
                self.path.unlink(missing_ok=True)
            else:
                self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
                payload = {"name": Path(title).name[:255], "segments": rows}
                atomic_write_text(self.path, json.dumps(payload, ensure_ascii=False))
            self.generation = generation
            return True

    def restore(self, choose):
        """Never grant or overwrite a path from a previous session."""
        with self.lock:
            if self.path.exists() or self.generation >= 0:
                return None
            for candidate in sorted(
                self.directory.glob("draft-*.json"), key=lambda f: f.stat().st_mtime, reverse=True
            ):
                if candidate.is_symlink():
                    continue
                try:
                    pid = int(candidate.name.split("-")[1])
                    if pid <= 0:
                        continue
                    if sys.platform == "darwin":
                        try:
                            os.kill(pid, 0)
                        except ProcessLookupError:
                            pass
                        else:
                            continue
                    payload = json.loads(candidate.read_text(encoding="utf-8"))
                    name = Path(payload["name"]).name
                    rows = payload["segments"]
                    if not isinstance(rows, list) or any(
                        not isinstance(r, dict)
                        or not isinstance(r.get("id"), int)
                        or not all(
                            isinstance(r.get(k), str)
                            for k in ("start", "end", "text", "translated")
                        )
                        for r in rows
                    ):
                        continue
                    choice = choose(name)
                    if choice == "discard":
                        candidate.unlink(missing_ok=True)
                        continue
                    if choice == "restore":
                        candidate.replace(self.path)
                        return {"name": name, "segments": rows}
                    return None
                except (OSError, KeyError, TypeError, ValueError):
                    log.warning("Skipping an unavailable recovery document", exc_info=True)
            return None


def write_copy(destination: Path, segments: list, source: Path | None = None) -> Path:
    from app.api.subtitles import write_edited_subtitle
    from app.security import grant_path

    if destination.suffix.lower().lstrip(".") not in SUBTITLE_EXTENSIONS:
        raise ValueError("请选择 SRT、VTT 或 ASS 格式。")
    write_edited_subtitle(destination, segments, source=source)
    return grant_path(destination)


class DesktopDocuments:
    """Bridge methods are deliberately limited to user-initiated file actions."""

    def __init__(self):
        from subforge.config import APPDATA_PATH

        self._journal = DraftJournal(APPDATA_PATH / "Recovery")
        self._ready = False
        self._closing = False
        self._permit_close = False

    def save_as_subtitle(self, name, rows, source=None):
        import webview

        try:
            name = Path(str(name)).name
            if Path(name).suffix.lower().lstrip(".") not in SUBTITLE_EXTENSIONS:
                name = Path(name).stem + ".srt"
            if sys.platform == "darwin":
                from desktop_macos import save_panel

                chosen = save_panel(name)
            else:
                chosen = webview.windows[0].create_file_dialog(
                    webview.FileDialog.SAVE, save_filename=name
                )
            if not chosen:
                return {"cancelled": True}
            path = chosen if isinstance(chosen, str) else chosen[0]
            from app.security import validate_path

            original = validate_path(source) if source else None
            return {"file_path": str(write_copy(Path(path), rows, original))}
        except Exception as exc:
            return {"error": getattr(exc, "detail", None) or str(exc)}

    def checkpoint(self, generation, title, rows):
        return self._journal.write(int(generation), str(title), rows)

    def confirm_document(self, action, title):
        if sys.platform != "darwin":
            import webview

            yes = webview.windows[0].create_confirmation_dialog
            if action == "recover":
                return "restore" if yes("恢复字幕", "打开上次的恢复稿？") else "cancel"
            if action == "task":
                return "discard" if yes("任务尚未结束", "停止任务并退出？") else "cancel"
            if yes("字幕尚未保存", "先保存修改？"):
                return "save"
            return "discard" if yes("放弃更改", "不保存并继续？") else "cancel"
        from desktop_macos import ask

        return ask(str(action), Path(str(title)).name)

    def restore_draft(self):
        return self._journal.restore(lambda title: self.confirm_document("recover", title))

    def show_error(self, message):
        if sys.platform != "darwin":
            return False
        from desktop_macos import show_error

        return show_error(message)

    def open_preferences(self, tab):
        if sys.platform != "darwin":
            return False
        from desktop_macos import show_preferences

        return show_preferences(tab)

    def opened_document(self, path):
        if sys.platform == "darwin":
            from desktop_macos import remember

            remember(path)

    def subtitle_menu(self):
        if sys.platform == "darwin":
            from desktop_macos import AppHelper, context_menu

            AppHelper.callAfter(context_menu)

    def desktop_ready(self):
        self._ready = True
        if sys.platform == "darwin":
            from desktop_macos import ready

            ready()

    def _should_close(self):
        # pywebview invokes this synchronously on the Cocoa main thread. Always
        # defer any JS or sheet, and only allow the approved second close.
        if self._permit_close or not self._ready:
            return True
        if not self._closing:
            self._closing = True
            if sys.platform == "darwin":
                from desktop_macos import request_close

                request_close(self)
            else:
                import webview

                threading.Thread(
                    target=webview.windows[0].evaluate_js,
                    args=("window.dispatchEvent(new Event('subforge:close'))",),
                    daemon=True,
                ).start()
        return False

    def finish_close(self, allow):
        if not self._closing:
            return
        self._closing = False
        if allow is not True:
            return
        self._permit_close = True
        if sys.platform == "darwin":
            from desktop_macos import close_main

            close_main()
        else:
            import webview

            webview.windows[0].destroy()
