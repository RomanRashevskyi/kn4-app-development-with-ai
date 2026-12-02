"""Audio engine: yt-dlp (search + direct stream URL) and python-vlc (playback).

Threading contract
------------------
* Public methods that may hit the network (play_now, next_track, previous_track,
  play_index) are BLOCKING -> call them from a worker thread, never the GUI thread.
* The Player never touches any GUI widget. It reports changes through the `emit`
  callback, which should just push (name, payload) onto a thread-safe queue.
* VLC's own event thread is deliberately not used: end-of-track is detected by
  polling `check_end()` from the GUI timer, which avoids calling VLC from inside
  its own callbacks (a classic deadlock).
"""
from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import vlc
from yt_dlp import YoutubeDL

log = logging.getLogger(__name__)

EmitFn = Callable[[str, object], None]

STREAM_URL_TTL = 4 * 3600  # YouTube stream URLs expire; re-resolve after 4h


class PlayerError(Exception):
    """Error with a message that is safe to show to the user."""


@dataclass(eq=False)  # eq=False -> identity comparison, so duplicate queries stay distinct
class Track:
    query: str = ""
    title: str = ""
    artist: str = ""
    stream_url: str = ""
    web_url: str = ""
    duration: int = 0  # seconds
    source: str = "youtube"  # "youtube" | "local"
    resolved: bool = False
    resolved_at: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def display(self) -> str:
        if self.artist and self.title:
            return f"{self.artist} — {self.title}"
        return self.title or self.query


# --------------------------------------------------------------------------- #
# Resolution helpers
# --------------------------------------------------------------------------- #
_YDL_OPTS = {
    "format": "bestaudio/best",
    "quiet": True,
    "no_warnings": True,
    "noplaylist": True,
    "skip_download": True,
    "socket_timeout": 15,
}


def _short(exc: Exception) -> str:
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else exc.__class__.__name__
    return text.replace("ERROR: ", "")[:160]


def _resolve_youtube(query: str) -> dict:
    try:
        with YoutubeDL(_YDL_OPTS) as ydl:
            info = ydl.extract_info(f"ytsearch1:{query}", download=False)
    except Exception as exc:  # yt-dlp raises many exception types
        raise PlayerError(f"Не вдалося знайти «{query}»: {_short(exc)}") from exc

    entry = (info.get("entries") or [None])[0] if info else None
    if not entry or not entry.get("url"):
        raise PlayerError(f"Нічого не знайдено за запитом «{query}»")

    raw_title = entry.get("track") or entry.get("title") or query
    artist = entry.get("artist") or entry.get("creator") or ""
    if isinstance(artist, (list, tuple)):
        artist = ", ".join(artist)
    if not artist:
        artist = entry.get("uploader") or entry.get("channel") or ""
    artist = artist.removesuffix(" - Topic").strip()

    title = raw_title
    # "Artist - Song" style uploads without proper music metadata
    if not entry.get("track") and " - " in raw_title:
        left, right = raw_title.split(" - ", 1)
        artist, title = left.strip(), right.strip()

    return {
        "title": title,
        "artist": artist,
        "stream_url": entry["url"],
        "web_url": entry.get("webpage_url") or "",
        "duration": int(entry.get("duration") or 0),
    }


def _track_from_local(path: str) -> Track:
    title = os.path.splitext(os.path.basename(path))[0]
    artist, duration = "", 0
    try:
        from mutagen import File as MutagenFile

        mf = MutagenFile(path, easy=True)
        if mf is not None:
            if mf.tags:
                title = (mf.tags.get("title") or [title])[0]
                artist = (mf.tags.get("artist") or [""])[0]
            if getattr(mf, "info", None) and getattr(mf.info, "length", None):
                duration = int(mf.info.length)
    except Exception:  # missing/corrupt tags are not fatal
        log.debug("mutagen failed for %s", path, exc_info=True)
    return Track(
        query=path, title=title, artist=artist, stream_url=path,
        duration=duration, source="local", resolved=True, resolved_at=time.time(),
    )


# --------------------------------------------------------------------------- #
# Player
# --------------------------------------------------------------------------- #
class Player:
    def __init__(self, emit: EmitFn, volume: int = 70):
        self.emit = emit
        self._instance = vlc.Instance("--no-video", "--quiet")
        self._mp = self._instance.media_player_new()
        self._lock = threading.RLock()
        self._token = 0  # bumps on every play request; stale async results are dropped
        self._advancing = False
        self.playlist: list[Track] = []
        self.index = -1
        self.volume = max(0, min(100, int(volume)))
        self._mp.audio_set_volume(self.volume)

    # ----------------------------- resolving ------------------------------- #
    def _ensure_resolved(self, track: Track) -> None:
        if track.source == "local":
            return
        with track._lock:
            fresh = track.resolved and (time.time() - track.resolved_at) < STREAM_URL_TTL
            if fresh:
                return
            data = _resolve_youtube(track.query)
            track.title = data["title"]
            track.artist = data["artist"]
            track.stream_url = data["stream_url"]
            track.web_url = data["web_url"]
            track.duration = data["duration"]
            track.resolved = True
            track.resolved_at = time.time()

    def _prefetch(self, tracks: list[Track]) -> None:
        for t in tracks:
            try:
                self._ensure_resolved(t)
            except Exception:
                continue  # reported when the track is actually played
            self.emit("queue_changed", None)

    # ------------------------------ playback ------------------------------- #
    def _play_track(self, track: Track) -> Track:
        """Blocking. Resolve (if needed) and start `track`. Raises PlayerError on failure."""
        with self._lock:
            if track not in self.playlist:
                raise PlayerError("Трек більше не в черзі")
            self._token += 1
            token = self._token
            self.index = self.playlist.index(track)
            self._mp.stop()
        self.emit("track_changed", track)
        self.emit("queue_changed", None)

        try:
            self._ensure_resolved(track)
        except Exception as exc:
            msg = str(exc) if isinstance(exc, PlayerError) else _short(exc)
            with self._lock:
                superseded = token != self._token
                if not superseded and track in self.playlist:
                    pos = self.playlist.index(track)
                    self.playlist.pop(pos)
                    self.index = pos - 1  # next_track() will pick the element now at `pos`
            self.emit("queue_changed", None)
            if superseded:
                return track
            self.emit("error", msg)
            raise PlayerError(msg) from exc

        with self._lock:
            if token != self._token or track not in self.playlist:
                return track  # user asked for something else while we were resolving
            self.index = self.playlist.index(track)
            media = self._instance.media_new(track.stream_url)
            if track.source == "youtube":
                media.add_option(":network-caching=3000")
            self._mp.set_media(media)
            self._mp.audio_set_volume(self.volume)
            self._mp.play()
            self._mp.audio_set_volume(self.volume)
        self.emit("track_changed", track)
        self.emit("queue_changed", None)
        return track

    def play_now(self, query: str) -> Track:
        """Search `query` on YouTube, insert it after the current track, play it. BLOCKING."""
        query = (query or "").strip()
        if not query:
            raise PlayerError("Порожній запит")
        track = Track(query=query, title=query)
        with self._lock:
            self.playlist.insert(self.index + 1, track)
        self.emit("queue_changed", None)
        return self._play_track(track)

    def add_to_queue(self, queries: list[str]) -> list[Track]:
        """Append tracks to the end of the queue (metadata is fetched in the background)."""
        tracks = [Track(query=q.strip(), title=q.strip()) for q in queries if q and q.strip()]
        if not tracks:
            return []
        with self._lock:
            self.playlist.extend(tracks)
        self.emit("queue_changed", None)
        threading.Thread(target=self._prefetch, args=(tracks,), daemon=True).start()
        return tracks

    def add_local_files(self, paths: list[str], play: bool = True) -> None:
        tracks = [_track_from_local(p) for p in paths]
        if not tracks:
            return
        with self._lock:
            pos = self.index + 1
            self.playlist[pos:pos] = tracks
        self.emit("queue_changed", None)
        if play:
            self._play_track(tracks[0])

    def play_index(self, i: int) -> Optional[Track]:
        with self._lock:
            if not (0 <= i < len(self.playlist)):
                return None
            track = self.playlist[i]
        return self._play_track(track)

    def next_track(self) -> Optional[Track]:
        """BLOCKING. Returns None when the queue has no next track."""
        with self._lock:
            nxt = self.index + 1
            if nxt >= len(self.playlist):
                return None
            track = self.playlist[nxt]
        return self._play_track(track)

    def previous_track(self) -> Optional[Track]:
        """Restart current track if >3s in, otherwise go to the previous one. BLOCKING."""
        if self._mp.get_time() > 3000:
            self._mp.set_time(0)
            return self.current()
        with self._lock:
            prev = self.index - 1
            if prev < 0:
                self._mp.set_time(0)
                return self.current()
            track = self.playlist[prev]
        return self._play_track(track)

    def pause(self) -> None:
        if self._mp.is_playing():
            self._mp.set_pause(1)

    def resume(self) -> None:
        state = self._mp.get_state()
        if state == vlc.State.Paused:
            self._mp.set_pause(0)
        elif state in (vlc.State.Stopped, vlc.State.Ended, vlc.State.NothingSpecial):
            self._mp.play()

    def toggle_pause(self) -> None:
        if self._mp.is_playing():
            self.pause()
        else:
            self.resume()

    def set_volume(self, level: int) -> int:
        self.volume = max(0, min(100, int(level)))
        self._mp.audio_set_volume(self.volume)
        self.emit("volume_changed", self.volume)
        return self.volume

    def seek(self, fraction: float) -> None:
        length = self._length_ms()
        if length > 0:
            self._mp.set_time(int(max(0.0, min(1.0, fraction)) * length))

    # ------------------------------ queries -------------------------------- #
    def current(self) -> Optional[Track]:
        with self._lock:
            if 0 <= self.index < len(self.playlist):
                return self.playlist[self.index]
        return None

    def get_queue(self) -> tuple[list[Track], int]:
        with self._lock:
            return list(self.playlist), self.index

    def _length_ms(self) -> int:
        length = self._mp.get_length()
        if length and length > 0:
            return length
        t = self.current()
        return (t.duration * 1000) if t and t.duration else 0

    def snapshot(self) -> dict:
        track = self.current()
        state = self._mp.get_state()
        return {
            "track": track,
            "playing": bool(self._mp.is_playing()),
            "loading": state in (vlc.State.Opening, vlc.State.Buffering)
            or (track is not None and not track.resolved),
            "pos": max(0, self._mp.get_time()),
            "length": self._length_ms(),
            "volume": self.volume,
        }

    # --------------------------- auto-advance ------------------------------ #
    def check_end(self) -> None:
        """Call periodically from the GUI timer. Cheap; spawns a thread when needed."""
        state = self._mp.get_state()
        if state not in (vlc.State.Ended, vlc.State.Error):
            return
        with self._lock:
            if self._advancing or self.index < 0:
                return
            self._advancing = True
        threading.Thread(target=self._advance, args=(state == vlc.State.Error,), daemon=True).start()

    def _advance(self, errored: bool) -> None:
        try:
            if errored:
                self.emit("error", "Помилка відтворення, пропускаю трек")
            for _ in range(10):  # skip over a few unplayable tracks at most
                try:
                    nxt = self.next_track()
                except PlayerError:
                    continue
                if nxt is None:
                    self._mp.stop()  # end of queue: stay on the last track, stopped
                    self.emit("track_changed", self.current())
                break
        finally:
            self._advancing = False

    def shutdown(self) -> None:
        try:
            self._mp.stop()
            self._mp.release()
            self._instance.release()
        except Exception:
            pass
