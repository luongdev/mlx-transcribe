"""
main.py
Orchestrator. curses split-pane UI on the main thread (VI top, EN bottom);
asyncio pipeline on a worker thread.
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
import threading
import time

from audio_capture import AudioCapture, AudioChunk, find_blackhole_device
from stt_engine import STTEngine, Transcript
from terminal_ui import TerminalUI
from translation_engine import TranslationEngine


async def pipeline(ui: TerminalUI, stop_evt: asyncio.Event):
    loop = asyncio.get_running_loop()

    audio_q: asyncio.Queue[AudioChunk] = asyncio.Queue(maxsize=16)
    text_q: asyncio.Queue[Transcript] = asyncio.Queue(maxsize=16)

    ui.set_status("loading models…")

    capture = AudioCapture(out_queue=audio_q, loop=loop)
    capture.start()

    stt = STTEngine()
    translator = TranslationEngine()

    ui.set_status("listening…")

    stt_task = asyncio.create_task(stt.run(audio_q, text_q), name="stt")

    async def translate_loop():
        while True:
            tr: Transcript = await text_q.get()
            # If STT has queued more transcripts while we were busy, the older
            # ones are already stale — skip to the freshest to stay real-time.
            dropped = 0
            while not text_q.empty():
                try:
                    tr = text_q.get_nowait()
                    dropped += 1
                except asyncio.QueueEmpty:
                    break
            en = tr.text
            t0 = time.perf_counter()
            ui.set_english(en)

            first_token_at = None
            async for delta in translator.translate_stream(en):
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                ui.append_vietnamese(delta)

            t1 = time.perf_counter()
            ttft = (first_token_at - t0) * 1000 if first_token_at else -1
            total = (t1 - t0) * 1000
            skipped_note = f" · skipped {dropped} stale" if dropped else ""
            ui.commit(
                f"last: {tr.duration_ms} ms audio · ttft {ttft:.0f} ms · "
                f"total {total:.0f} ms{skipped_note} · listening…"
            )

    translate_task = asyncio.create_task(translate_loop(), name="translate")

    try:
        await stop_evt.wait()
    finally:
        for t in (stt_task, translate_task):
            t.cancel()
        capture.stop()
        await asyncio.gather(stt_task, translate_task, return_exceptions=True)


def run_pipeline_in_thread(ui: TerminalUI,
                           ready: threading.Event,
                           stop_container: dict):
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    stop_evt = asyncio.Event()
    stop_container["set"] = lambda: loop.call_soon_threadsafe(stop_evt.set)
    ready.set()
    try:
        loop.run_until_complete(pipeline(ui, stop_evt))
    except Exception as exc:
        ui.set_status(f"pipeline error: {exc}")
    finally:
        loop.close()


def main():
    # Fail fast with a helpful device listing if BlackHole isn't there.
    try:
        find_blackhole_device()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)

    # SHOW_ENGLISH=0 (or false/no) starts with the EN pane hidden.
    # Press 'e' anytime to toggle.
    show_en = os.environ.get("SHOW_ENGLISH", "1").lower() not in (
        "0", "false", "no", "off"
    )
    ui = TerminalUI(show_english=show_en)

    ready = threading.Event()
    stop_container: dict = {}
    worker = threading.Thread(
        target=run_pipeline_in_thread,
        args=(ui, ready, stop_container),
        name="pipeline",
        daemon=True,
    )
    worker.start()
    ready.wait()

    def _graceful_exit(*_):
        if "set" in stop_container:
            stop_container["set"]()
        ui.stop()

    signal.signal(signal.SIGINT, _graceful_exit)
    signal.signal(signal.SIGTERM, _graceful_exit)

    # Blocks on main thread until q/Esc/Ctrl-C or stop().
    ui.run()

    if "set" in stop_container:
        stop_container["set"]()
    worker.join(timeout=3.0)


if __name__ == "__main__":
    main()
