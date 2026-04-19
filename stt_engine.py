"""
stt_engine.py
Wrap mlx-whisper for streaming-style transcription of VAD-segmented audio.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

import numpy as np

import mlx_whisper

from audio_capture import AudioChunk


DEFAULT_MODEL = "mlx-community/whisper-tiny.en-mlx"


@dataclass
class Transcript:
    text: str
    duration_ms: int


class STTEngine:
    def __init__(self, model_repo: str = DEFAULT_MODEL):
        self._model_repo = model_repo
        # Warm the model cache so the first real utterance isn't a cold start.
        print(f"[stt] warming model: {model_repo}")
        silence = np.zeros(16_000, dtype=np.float32)
        try:
            mlx_whisper.transcribe(
                silence, path_or_hf_repo=model_repo, language="en", fp16=True
            )
        except Exception as exc:
            print(f"[stt] warmup warning: {exc}")

    def _transcribe_sync(self, audio: np.ndarray) -> str:
        result = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=self._model_repo,
            language="en",
            task="transcribe",
            fp16=True,
            condition_on_previous_text=False,  # avoid drift in streaming chunks
            no_speech_threshold=0.6,
        )
        return (result.get("text") or "").strip()

    async def run(self,
                  audio_q: asyncio.Queue[AudioChunk],
                  text_q: asyncio.Queue[Transcript]):
        loop = asyncio.get_running_loop()
        while True:
            chunk: AudioChunk = await audio_q.get()
            try:
                text = await loop.run_in_executor(
                    None, self._transcribe_sync, chunk.pcm
                )
            except Exception as exc:
                print(f"[stt] transcribe failed: {exc}")
                continue

            low = text.lower().strip(" .,!?")
            if not low or low in {"you", "thank you", "thanks", "bye",
                                   "okay", "ok", "mm", "hmm", "uh", "um"}:
                # Whisper hallucinates these on near-silence; skip.
                continue

            await text_q.put(Transcript(text=text, duration_ms=chunk.duration_ms))
