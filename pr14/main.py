"""Entry point: wires Player + MusicAssistant + GUI together."""
import logging
import os
import queue
import sys

from dotenv import load_dotenv


def main() -> None:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    events: queue.Queue = queue.Queue()  # thread-safe bridge: workers -> GUI

    try:
        from player import Player
        player = Player(
            emit=lambda name, payload: events.put((name, payload)),
            volume=int(os.getenv("DEFAULT_VOLUME", "70")),
        )
    except (ImportError, OSError) as exc:
        print(f"Не вдалося ініціалізувати VLC: {exc}\n"
              "Встанови VLC (64-bit, тієї ж розрядності що й Python) — див. README.md.")
        sys.exit(1)

    assistant = None
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key and api_key != "your_gemini_api_key_here":
        from ai_assistant import MusicAssistant
        assistant = MusicAssistant(
            player,
            api_key=api_key,
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            use_guard=os.getenv("GUARD_CLASSIFIER", "true").lower() != "false",
        )

    from ui import App
    App(player, assistant, events).mainloop()


if __name__ == "__main__":
    main()
