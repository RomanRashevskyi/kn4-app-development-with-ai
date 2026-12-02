"""CustomTkinter GUI. Left: player + queue. Right: AI chat."""
from __future__ import annotations

import queue
import re
import threading
from tkinter import filedialog
from typing import Callable, Optional

import customtkinter as ctk

from ai_assistant import MusicAssistant
from player import Player, PlayerError

BG = "#0f0f14"
PANEL = "#17171f"
CARD = "#1e1e29"
ROW_ACTIVE = "#2b2b44"
ACCENT = "#8b5cf6"
ACCENT_HOVER = "#7c3aed"
MUTED = "#8b8ba3"
TEXT = "#ececf4"
ERROR = "#f87171"

WELCOME = ("Привіт! Я музичний асистент 🎧\n"
           "Попроси увімкнути трек, артиста чи жанр (наприклад: «Увімкни Psychonaut 4» "
           "або «Play some post-punk»), або спитай про музику та сенс пісень.")

_MD_INLINE_RE = re.compile(
    r"(\*\*\*[^*\n]+?\*\*\*|\*\*[^*\n]+?\*\*|\*[^*\n]+?\*|`[^`\n]+?`)"
)


def _fmt(ms: int) -> str:
    s = max(0, int(ms // 1000))
    return f"{s // 60}:{s % 60:02d}"


class App(ctk.CTk):
    def __init__(self, player: Player, assistant: Optional[MusicAssistant], events: queue.Queue):
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")
        super().__init__(fg_color=BG)

        self.player = player
        self.assistant = assistant
        self.events = events
        self._dragging = False
        self._ai_busy = False
        self._status_job: Optional[str] = None

        self.title("AI Music Player")
        self.geometry("1200x740")
        self.minsize(1000, 620)
        self.grid_columnconfigure(0, weight=3, uniform="cols")
        self.grid_columnconfigure(1, weight=2, uniform="cols")
        self.grid_rowconfigure(0, weight=1)

        self._build_player_panel()
        self._build_chat_panel()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(100, self._pump_events)
        self.after(500, self._tick)

    def _build_player_panel(self) -> None:
        left = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=18)
        left.grid(row=0, column=0, sticky="nsew", padx=(16, 8), pady=16)
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(7, weight=1)

        card = ctk.CTkFrame(left, fg_color=CARD, corner_radius=14)
        card.grid(row=0, column=0, sticky="ew", padx=16, pady=(16, 10))
        card.grid_columnconfigure(0, weight=1)
        self.title_lbl = ctk.CTkLabel(card, text="Нічого не грає", font=ctk.CTkFont(size=22, weight="bold"),
                                      text_color=TEXT, wraplength=520, justify="left", anchor="w")
        self.title_lbl.grid(row=0, column=0, sticky="ew", padx=18, pady=(16, 2))
        self.artist_lbl = ctk.CTkLabel(card, text="Знайди трек або попроси асистента",
                                       font=ctk.CTkFont(size=14), text_color=MUTED, anchor="w")
        self.artist_lbl.grid(row=1, column=0, sticky="ew", padx=18, pady=(0, 16))

        prog = ctk.CTkFrame(left, fg_color="transparent")
        prog.grid(row=1, column=0, sticky="ew", padx=20, pady=(6, 0))
        prog.grid_columnconfigure(1, weight=1)
        self.time_lbl = ctk.CTkLabel(prog, text="0:00", text_color=MUTED, width=44)
        self.time_lbl.grid(row=0, column=0)
        self.progress = ctk.CTkSlider(prog, from_=0, to=1, height=16, progress_color=ACCENT,
                                      button_color=ACCENT, button_hover_color=ACCENT_HOVER)
        self.progress.set(0)
        self.progress.grid(row=0, column=1, sticky="ew", padx=8)
        self.progress.bind("<ButtonPress-1>", lambda e: setattr(self, "_dragging", True), add="+")
        self.progress.bind("<ButtonRelease-1>", self._seek_release, add="+")
        self.total_lbl = ctk.CTkLabel(prog, text="0:00", text_color=MUTED, width=44)
        self.total_lbl.grid(row=0, column=2)

        ctl = ctk.CTkFrame(left, fg_color="transparent")
        ctl.grid(row=2, column=0, pady=10)
        btn = dict(width=52, height=52, corner_radius=26, fg_color=CARD, hover_color=ROW_ACTIVE,
                   font=ctk.CTkFont(size=20), text_color=TEXT)
        ctk.CTkButton(ctl, text="⏮", command=lambda: self._bg(self.player.previous_track), **btn).grid(row=0, column=0, padx=8)
        self.play_btn = ctk.CTkButton(ctl, text="▶", command=self.player.toggle_pause,
                                      **{**btn, "width": 64, "height": 64, "corner_radius": 32,
                                         "fg_color": ACCENT, "hover_color": ACCENT_HOVER})
        self.play_btn.grid(row=0, column=1, padx=8)
        ctk.CTkButton(ctl, text="⏭", command=lambda: self._bg(self.player.next_track), **btn).grid(row=0, column=2, padx=8)

        vol = ctk.CTkFrame(left, fg_color="transparent")
        vol.grid(row=3, column=0, sticky="ew", padx=20)
        vol.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(vol, text="🔊", text_color=MUTED).grid(row=0, column=0)
        self.volume = ctk.CTkSlider(vol, from_=0, to=100, number_of_steps=100, progress_color=ACCENT,
                                    button_color=ACCENT, button_hover_color=ACCENT_HOVER,
                                    command=lambda v: self.player.set_volume(int(v)))
        self.volume.set(self.player.volume)
        self.volume.grid(row=0, column=1, sticky="ew", padx=8)

        search = ctk.CTkFrame(left, fg_color="transparent")
        search.grid(row=4, column=0, sticky="ew", padx=16, pady=(16, 6))
        search.grid_columnconfigure(0, weight=1)
        self.search_entry = ctk.CTkEntry(search, placeholder_text="Пошук на YouTube: виконавець або назва…",
                                         height=38, fg_color=CARD, border_width=0)
        self.search_entry.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.search_entry.bind("<Return>", self._search_play)
        ctk.CTkButton(search, text="Грати", width=80, height=38, fg_color=ACCENT,
                      hover_color=ACCENT_HOVER, command=self._search_play).grid(row=0, column=1)
        ctk.CTkButton(search, text="📁", width=44, height=38, fg_color=CARD, hover_color=ROW_ACTIVE,
                      command=self._open_files).grid(row=0, column=2, padx=(8, 0))

        self.status_lbl = ctk.CTkLabel(left, text="", text_color=ERROR, anchor="w", wraplength=520, justify="left")
        self.status_lbl.grid(row=5, column=0, sticky="ew", padx=20)

        ctk.CTkLabel(left, text="Черга", font=ctk.CTkFont(size=15, weight="bold"),
                     text_color=TEXT, anchor="w").grid(row=6, column=0, sticky="ew", padx=20, pady=(8, 4))
        self.queue_frame = ctk.CTkScrollableFrame(left, fg_color=CARD, corner_radius=12)
        self.queue_frame.grid(row=7, column=0, sticky="nsew", padx=16, pady=(0, 16))
        self.queue_frame.grid_columnconfigure(0, weight=1)

    def _build_chat_panel(self) -> None:
        right = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=18)
        right.grid(row=0, column=1, sticky="nsew", padx=(8, 16), pady=16)
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(right, text="🎧  AI-асистент", font=ctk.CTkFont(size=18, weight="bold"),
                     text_color=TEXT, anchor="w").grid(row=0, column=0, sticky="ew", padx=20, pady=(16, 8))

        self.chat_box = ctk.CTkTextbox(right, fg_color=CARD, corner_radius=12, wrap="word",
                                       text_color=TEXT, font=ctk.CTkFont(size=14), state="disabled")
        self.chat_box.grid(row=1, column=0, sticky="nsew", padx=16)

        inner = self.chat_box._textbox
        base_family = self.chat_box.cget("font").cget("family")
        inner.tag_config("user_name", foreground=ACCENT, font=(base_family, 14, "bold"))
        inner.tag_config("ai_name", foreground="#34d399", font=(base_family, 14, "bold"))
        inner.tag_config("user", foreground=TEXT, font=(base_family, 14))
        inner.tag_config("ai", foreground=TEXT, font=(base_family, 14))
        inner.tag_config("bold", foreground="#ffffff", font=(base_family, 14, "bold"))
        inner.tag_config("italic", foreground="#d8d8ec", font=(base_family, 14, "italic"))
        inner.tag_config("bold_italic", foreground="#ffffff", font=(base_family, 14, "bold italic"))
        inner.tag_config("heading", foreground="#c4b5fd", font=(base_family, 16, "bold"))
        inner.tag_config("code", foreground="#a78bfa", background="#15151e", font=("Consolas", 13))

        self.chat_status = ctk.CTkLabel(right, text="", text_color=MUTED, anchor="w")
        self.chat_status.grid(row=2, column=0, sticky="ew", padx=20, pady=(4, 0))

        inp = ctk.CTkFrame(right, fg_color="transparent")
        inp.grid(row=3, column=0, sticky="ew", padx=16, pady=(4, 16))
        inp.grid_columnconfigure(0, weight=1)
        self.chat_entry = ctk.CTkEntry(inp, placeholder_text="Напиши, що увімкнути, або спитай про музику…",
                                       height=40, fg_color=CARD, border_width=0)
        self.chat_entry.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.chat_entry.bind("<Return>", self._send)
        self.send_btn = ctk.CTkButton(inp, text="➤", width=48, height=40, fg_color=ACCENT,
                                      hover_color=ACCENT_HOVER, command=self._send)
        self.send_btn.grid(row=0, column=1)

        if self.assistant is None:
            self._append("ai", "⚠️ GEMINI_API_KEY не знайдено у .env — чат вимкнено. "
                               "Плеєр працює (пошук і локальні файли).")
            self.chat_entry.configure(state="disabled")
            self.send_btn.configure(state="disabled")
        else:
            self._append("ai", WELCOME)

    def _bg(self, fn: Callable[[], object]) -> None:
        def run():
            try:
                fn()
            except PlayerError:
                pass
            except Exception as exc:
                self.events.put(("error", f"Помилка: {exc}"))
        threading.Thread(target=run, daemon=True).start()

    def _search_play(self, _event=None) -> None:
        q = self.search_entry.get().strip()
        if not q:
            return
        self.search_entry.delete(0, "end")
        self._bg(lambda: self.player.play_now(q))

    def _open_files(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Обери аудіофайли",
            filetypes=[("Аудіо", "*.mp3 *.flac *.wav *.ogg *.m4a *.opus *.aac"), ("Усі файли", "*.*")],
        )
        if paths:
            self._bg(lambda: self.player.add_local_files(list(paths)))

    def _seek_release(self, _event) -> None:
        self.player.seek(self.progress.get())
        self._dragging = False

    def _send(self, _event=None) -> None:
        if self._ai_busy or self.assistant is None:
            return
        text = self.chat_entry.get().strip()
        if not text:
            return
        self.chat_entry.delete(0, "end")
        self._append("user", text)
        self._set_busy(True)

        def worker():
            self.events.put(("ai_reply", self.assistant.ask(text)))
        threading.Thread(target=worker, daemon=True).start()

    def _set_busy(self, busy: bool) -> None:
        self._ai_busy = busy
        self.send_btn.configure(state="disabled" if busy else "normal")
        self.chat_status.configure(text="Асистент думає…" if busy else "")

    def _insert_markdown(self, tb: ctk.CTkTextbox, text: str, default_tag: str) -> None:
        lines = text.split("\n")
        for idx, line in enumerate(lines):
            stripped = line.lstrip()
            if stripped.startswith(("# ", "## ", "### ")):
                clean = stripped.lstrip("#").strip()
                tb.insert("end", clean, "heading")
            else:
                if stripped.startswith(("* ", "- ")):
                    line = line.replace("* ", "• ", 1).replace("- ", "• ", 1)
                pos = 0
                for match in _MD_INLINE_RE.finditer(line):
                    if match.start() > pos:
                        tb.insert("end", line[pos:match.start()], default_tag)
                    token = match.group(0)
                    if token.startswith("***") and token.endswith("***"):
                        tb.insert("end", token[3:-3], "bold_italic")
                    elif token.startswith("**") and token.endswith("**"):
                        tb.insert("end", token[2:-2], "bold")
                    elif token.startswith("*") and token.endswith("*"):
                        tb.insert("end", token[1:-1], "italic")
                    elif token.startswith("`") and token.endswith("`"):
                        tb.insert("end", token[1:-1], "code")
                    pos = match.end()
                if pos < len(line):
                    tb.insert("end", line[pos:], default_tag)
            if idx < len(lines) - 1:
                tb.insert("end", "\n", default_tag)

    def _append(self, who: str, text: str) -> None:
        name = "Ти" if who == "user" else "Асистент"
        tb = self.chat_box
        tb.configure(state="normal")
        tb.insert("end", f"{name}\n", f"{who}_name")
        if who == "ai":
            self._insert_markdown(tb, text, "ai")
        else:
            tb.insert("end", text, "user")
        tb.insert("end", "\n\n", who)
        tb.configure(state="disabled")
        tb.see("end")

    def _show_status(self, msg: str) -> None:
        if self._status_job:
            self.after_cancel(self._status_job)
        self.status_lbl.configure(text=msg)
        self._status_job = self.after(7000, lambda: self.status_lbl.configure(text=""))

    def _render_queue(self) -> None:
        tracks, idx = self.player.get_queue()
        for w in self.queue_frame.winfo_children():
            w.destroy()
        if not tracks:
            ctk.CTkLabel(self.queue_frame, text="Черга порожня", text_color=MUTED).grid(row=0, column=0, pady=12)
            return
        for i, t in enumerate(tracks[:200]):
            active = i == idx
            prefix = "▶  " if active else f"{i + 1}.  "
            ctk.CTkButton(
                self.queue_frame, text=prefix + t.display, anchor="w", height=32,
                fg_color=ROW_ACTIVE if active else "transparent", hover_color=ROW_ACTIVE,
                text_color=TEXT if active else MUTED,
                command=lambda i=i: self._bg(lambda: self.player.play_index(i)),
            ).grid(row=i, column=0, sticky="ew", pady=1)

    def _refresh(self) -> None:
        s = self.player.snapshot()
        t = s["track"]
        if t is None:
            self.title_lbl.configure(text="Нічого не грає")
            self.artist_lbl.configure(text="Знайди трек або попроси асистента")
        else:
            self.title_lbl.configure(text=t.title or t.query)
            self.artist_lbl.configure(text=t.artist or ("Завантаження…" if s["loading"] else ""))
        self.play_btn.configure(text="⏸" if s["playing"] else "▶")
        if s["length"] > 0:
            if not self._dragging:
                self.progress.set(min(1.0, s["pos"] / s["length"]))
            self.total_lbl.configure(text=_fmt(s["length"]))
        else:
            if not self._dragging:
                self.progress.set(0)
            self.total_lbl.configure(text="0:00")
        self.time_lbl.configure(text=_fmt(s["pos"]))

    def _pump_events(self) -> None:
        try:
            while True:
                name, payload = self.events.get_nowait()
                if name == "track_changed":
                    self._refresh()
                elif name == "queue_changed":
                    self._render_queue()
                elif name == "volume_changed":
                    self.volume.set(payload)
                elif name == "error":
                    self._show_status(str(payload))
                elif name == "ai_reply":
                    self._append("ai", str(payload))
                    self._set_busy(False)
        except queue.Empty:
            pass
        self.after(100, self._pump_events)

    def _tick(self) -> None:
        self._refresh()
        self.player.check_end()
        self.after(500, self._tick)

    def _on_close(self) -> None:
        self.player.shutdown()
        self.destroy()
