"""
audio_capture.py
Capture system audio from BlackHole 2ch, run WebRTC VAD, and emit
utterance-sized float32 numpy chunks (16 kHz, mono) into an asyncio.Queue.
"""

from __future__ import annotations

import asyncio
import queue
import sys
import threading
from dataclasses import dataclass

import numpy as np
import sounddevice as sd
import webrtcvad

TARGET_SR = 16_000          # Whisper expects 16 kHz mono
FRAME_MS = 30               # VAD frame size: 10 / 20 / 30 ms only
FRAME_SAMPLES = TARGET_SR * FRAME_MS // 1000
VAD_AGGRESSIVENESS = 3      # 0 (least) .. 3 (most aggressive filtering)

# Utterance segmentation — tuned for low-latency streaming feel.
MIN_UTTERANCE_MS = 250       # drop anything shorter — usually noise
MAX_UTTERANCE_MS = 2_500     # force-flush monologues so we don't stall
SILENCE_HANGOVER_MS = 220    # short hangover = snappy utterance boundaries


@dataclass
class AudioChunk:
    pcm: np.ndarray   # float32, mono, 16 kHz, range [-1, 1]
    duration_ms: int


def find_blackhole_device() -> int:
    """Return the sounddevice input index for 'BlackHole 2ch', or raise."""
    devices = sd.query_devices()
    for idx, dev in enumerate(devices):
        name = dev.get("name", "")
        if "BlackHole 2ch" in name and dev.get("max_input_channels", 0) > 0:
            return idx

    lines = ["BlackHole 2ch not found as an input device.", "Available input devices:"]
    for idx, dev in enumerate(devices):
        if dev.get("max_input_channels", 0) > 0:
            lines.append(f"  [{idx}] {dev['name']} "
                         f"(in={dev['max_input_channels']}, "
                         f"sr={int(dev['default_samplerate'])})")
    raise RuntimeError("\n".join(lines))


class AudioCapture:
    def __init__(self, out_queue: asyncio.Queue, loop: asyncio.AbstractEventLoop):
        self._out_queue = out_queue
        self._loop = loop
        self._vad = webrtcvad.Vad(VAD_AGGRESSIVENESS)
        self._raw_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=200)
        self._stream: sd.InputStream | None = None
        self._worker: threading.Thread | None = None
        self._stop = threading.Event()
        self._device_index: int | None = None
        self._device_sr: int = TARGET_SR

    # ----- sounddevice callback (runs on audio thread) --------------------
    def _sd_callback(self, indata, frames, time_info, status):
        if status:
            print(f"[audio] status: {status}", file=sys.stderr)
        # Downmix stereo -> mono (BlackHole is 2ch) and copy out of the driver buffer.
        mono = indata.mean(axis=1).astype(np.float32, copy=False)
        try:
            self._raw_q.put_nowait(mono.copy())
        except queue.Full:
            # Drop oldest to stay real-time
            try:
                self._raw_q.get_nowait()
                self._raw_q.put_nowait(mono.copy())
            except queue.Empty:
                pass

    # ----- worker thread: resample, VAD-segment, emit utterances ----------
    def _worker_loop(self):
        carry = np.zeros(0, dtype=np.float32)
        utterance: list[np.ndarray] = []
        voiced_ms = 0
        silence_ms = 0
        in_utterance = False

        resample_ratio = TARGET_SR / self._device_sr

        while not self._stop.is_set():
            try:
                block = self._raw_q.get(timeout=0.1)
            except queue.Empty:
                continue

            # Cheap linear resample if device sr != 16k
            if self._device_sr != TARGET_SR:
                n_out = int(round(len(block) * resample_ratio))
                if n_out > 0:
                    xp = np.linspace(0, 1, len(block), endpoint=False, dtype=np.float32)
                    fp = block
                    x_new = np.linspace(0, 1, n_out, endpoint=False, dtype=np.float32)
                    block = np.interp(x_new, xp, fp).astype(np.float32)

            carry = np.concatenate([carry, block])

            # Process whole VAD frames out of `carry`
            while len(carry) >= FRAME_SAMPLES:
                frame = carry[:FRAME_SAMPLES]
                carry = carry[FRAME_SAMPLES:]

                pcm16 = np.clip(frame * 32768.0, -32768, 32767).astype(np.int16)
                try:
                    is_speech = self._vad.is_speech(pcm16.tobytes(), TARGET_SR)
                except Exception:
                    is_speech = False

                if is_speech:
                    utterance.append(frame)
                    voiced_ms += FRAME_MS
                    silence_ms = 0
                    in_utterance = True
                elif in_utterance:
                    utterance.append(frame)       # keep trailing silence in clip
                    silence_ms += FRAME_MS

                total_ms = voiced_ms + silence_ms
                should_flush = in_utterance and (
                    silence_ms >= SILENCE_HANGOVER_MS
                    or total_ms >= MAX_UTTERANCE_MS
                )
                if should_flush:
                    if voiced_ms >= MIN_UTTERANCE_MS:
                        pcm = np.concatenate(utterance)
                        self._emit(AudioChunk(pcm=pcm, duration_ms=total_ms))
                    utterance.clear()
                    voiced_ms = silence_ms = 0
                    in_utterance = False

    def _emit(self, chunk: AudioChunk):
        # Hop back onto the asyncio loop thread.
        asyncio.run_coroutine_threadsafe(self._out_queue.put(chunk), self._loop)

    # ----- lifecycle ------------------------------------------------------
    def start(self):
        self._device_index = find_blackhole_device()
        dev_info = sd.query_devices(self._device_index)
        self._device_sr = int(dev_info["default_samplerate"]) or TARGET_SR

        print(f"[audio] capturing from [{self._device_index}] "
              f"{dev_info['name']} @ {self._device_sr} Hz")

        self._stream = sd.InputStream(
            device=self._device_index,
            channels=2,
            samplerate=self._device_sr,
            dtype="float32",
            blocksize=0,                    # let CoreAudio pick
            callback=self._sd_callback,
        )
        self._stream.start()

        self._worker = threading.Thread(target=self._worker_loop,
                                        name="vad-segmenter", daemon=True)
        self._worker.start()

    def stop(self):
        self._stop.set()
        if self._stream is not None:
            try:
                self._stream.stop(); self._stream.close()
            except Exception:
                pass
        if self._worker is not None:
            self._worker.join(timeout=1.0)
