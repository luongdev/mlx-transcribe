"""
terminal_ui.py
Split-pane curses UI:
   ┌──────────────────────────┐
   │  Vietnamese (upper)      │  ← bold, grows from bottom
   │                          │
   ├──────────────────────────┤
   │  English (lower, dim)    │
   └──────────────────────────┘
    ▸ status line (ttft / total ms)

Thread model: asyncio worker pushes state via the `set_english / append_vi /
commit` API (all cheap, lock-guarded). The main thread owns curses and redraws
on a short poll when a dirty flag is set.
"""

from __future__ import annotations

import curses
import locale
import textwrap
import threading
import time
from dataclasses import dataclass, field


# Ensure UTF-8 so Vietnamese renders correctly under ncurses.
locale.setlocale(locale.LC_ALL, "")


@dataclass
class _State:
    vi_history: list[str] = field(default_factory=list)
    en_history: list[str] = field(default_factory=list)
    current_vi: str = ""
    current_en: str = ""
    status: str = "listening…"


class TerminalUI:
    MAX_HISTORY = 40
    POLL_SEC = 0.03
    # Reading width — caps how wide any line renders, regardless of terminal
    # size. Long single-line sentences + narrow terminal still word-wrap, but
    # in a wide terminal we center a comfortable column instead of sprawling.
    READING_WIDTH = 72
    SIDE_PADDING = 2        # cells of empty space on each side of the column

    def __init__(self, show_english: bool = True):
        self._lock = threading.Lock()
        self._state = _State()
        self._dirty = threading.Event()
        self._should_exit = threading.Event()
        self._stdscr: "curses._CursesWindow | None" = None
        self._show_english = show_english

    # ---------- public API (thread-safe) -------------------------------
    def set_english(self, en: str):
        with self._lock:
            self._state.current_en = en.strip()
            self._state.current_vi = ""
        self._dirty.set()

    def append_vietnamese(self, delta: str):
        with self._lock:
            self._state.current_vi += delta
        self._dirty.set()

    def commit(self, status: str = "listening…"):
        with self._lock:
            s = self._state
            if s.current_en:
                s.en_history.append(s.current_en)
                s.en_history[:] = s.en_history[-self.MAX_HISTORY:]
            if s.current_vi.strip():
                s.vi_history.append(s.current_vi.strip())
                s.vi_history[:] = s.vi_history[-self.MAX_HISTORY:]
            s.current_en = ""
            s.current_vi = ""
            s.status = status
        self._dirty.set()

    def set_status(self, status: str):
        with self._lock:
            self._state.status = status
        self._dirty.set()

    def stop(self):
        self._should_exit.set()
        self._dirty.set()

    # ---------- main thread entry point --------------------------------
    def run(self):
        """Blocks on the main thread until stop() is called or Ctrl-C."""
        try:
            curses.wrapper(self._main_loop)
        except KeyboardInterrupt:
            pass

    # ---------- curses internals ---------------------------------------
    def _main_loop(self, stdscr):
        self._stdscr = stdscr
        curses.curs_set(0)
        stdscr.nodelay(True)
        stdscr.timeout(int(self.POLL_SEC * 1000))

        curses.start_color()
        try:
            curses.use_default_colors()
            bg = -1
        except curses.error:
            bg = curses.COLOR_BLACK
        curses.init_pair(1, curses.COLOR_YELLOW, bg)   # VI
        curses.init_pair(2, curses.COLOR_CYAN,   bg)   # EN
        curses.init_pair(3, curses.COLOR_GREEN,  bg)   # status
        curses.init_pair(4, curses.COLOR_BLUE,   bg)   # divider

        self._draw()

        while not self._should_exit.is_set():
            # Block on key for up to POLL_SEC; either input or timeout wakes us.
            ch = stdscr.getch()
            if ch == curses.KEY_RESIZE:
                self._dirty.set()
            elif ch in (ord("q"), ord("Q"), 27):       # q / Esc
                self._should_exit.set()
                break
            elif ch in (ord("e"), ord("E")):           # toggle EN pane
                self._show_english = not self._show_english
                self._dirty.set()

            if self._dirty.is_set():
                self._dirty.clear()
                try:
                    self._draw()
                except curses.error:
                    pass  # swallow transient resize errors

    def _snapshot(self) -> _State:
        with self._lock:
            return _State(
                vi_history=list(self._state.vi_history),
                en_history=list(self._state.en_history),
                current_vi=self._state.current_vi,
                current_en=self._state.current_en,
                status=self._state.status,
            )

    def _draw(self):
        stdscr = self._stdscr
        assert stdscr is not None
        s = self._snapshot()

        stdscr.erase()
        h, w = stdscr.getmaxyx()
        if h < 6 or w < 20:
            stdscr.addnstr(0, 0, "terminal too small", w - 1)
            stdscr.refresh()
            return

        # Layout: [status:1] [top:top_h] [divider:1]? [bot:bot_h]?
        status_h = 1
        top_top = 1
        if self._show_english:
            divider_y = 1 + (h - status_h - 1) // 2
            top_h = divider_y - top_top
            bot_top = divider_y + 1
            bot_h = h - bot_top
        else:
            divider_y = -1              # no divider drawn
            top_h = h - status_h
            bot_top = h
            bot_h = 0

        # Center a reading column within the terminal.
        col_w = max(20, min(self.READING_WIDTH,
                            w - 2 * self.SIDE_PADDING))
        col_x = max(self.SIDE_PADDING, (w - col_w) // 2)

        # --- status bar (row 0) ----------------------------------------
        en_hint = "EN on" if self._show_english else "EN off"
        status = (f" ▸ {s.status}   "
                  f"[e: {en_hint} · q/Esc: quit] ")
        stdscr.addnstr(0, 0, status.ljust(w - 1)[:w - 1], w - 1,
                       curses.color_pair(3) | curses.A_BOLD)

        # --- Vietnamese pane (top), grow bottom-up ---------------------
        vi_block = list(s.vi_history)
        if s.current_vi:
            vi_block.append(s.current_vi)
        vi_lines = self._render_block(vi_block, col_w)
        vi_visible = vi_lines[-top_h:] if top_h > 0 else []
        y = top_top + max(0, top_h - len(vi_visible))
        for line in vi_visible:
            attr = curses.color_pair(1) | curses.A_BOLD
            if line == "":
                attr = curses.A_DIM
            stdscr.addnstr(y, col_x, line, col_w, attr)
            y += 1

        if self._show_english:
            # --- divider ---------------------------------------------
            try:
                stdscr.hline(divider_y, 0, curses.ACS_HLINE, w,
                             curses.color_pair(4))
            except curses.error:
                stdscr.addnstr(divider_y, 0, "-" * (w - 1), w - 1,
                               curses.color_pair(4))

            # --- English pane (bottom), grow bottom-up ---------------
            en_block = list(s.en_history)
            if s.current_en:
                en_block.append(s.current_en)
            en_lines = self._render_block(en_block, col_w)
            en_visible = en_lines[-bot_h:] if bot_h > 0 else []
            y = bot_top + max(0, bot_h - len(en_visible))
            for line in en_visible:
                attr = curses.color_pair(2) | curses.A_DIM
                stdscr.addnstr(y, col_x, line, col_w, attr)
                y += 1

        stdscr.refresh()

    @staticmethod
    def _render_block(items: list[str], width: int) -> list[str]:
        """Wrap each item at `width`, separate items by one blank line."""
        out: list[str] = []
        for i, text in enumerate(items):
            if i > 0:
                out.append("")
            out.extend(_wrap(text, width))
        return out


def _wrap(text: str, width: int) -> list[str]:
    """Word-wrap preserving whitespace semantics. Returns >=1 line."""
    if width <= 0 or not text:
        return [text]
    lines = textwrap.wrap(
        text,
        width=width,
        break_long_words=True,
        break_on_hyphens=False,
        drop_whitespace=True,
        replace_whitespace=True,
    )
    return lines or [""]
