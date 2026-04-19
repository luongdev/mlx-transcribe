"""
translation_engine.py
Stream English -> Vietnamese via a 4-bit quantized MLX LLM.
"""

from __future__ import annotations

import asyncio
import os
from typing import AsyncIterator, Callable

from mlx_lm import load, stream_generate

# Override with env var TRANSLATE_MODEL. Worthwhile alternatives:
#   mlx-community/gemma-4-31b-it-4bit          ← highest quality (33B dense)
#   mlx-community/gemma-4-26b-a4b-it-4bit      ← DEFAULT: 27B MoE / 4B active
#   mlx-community/gemma-4-e4b-it-4bit          ← 8B / 4B active, balanced
#   mlx-community/gemma-4-e2b-it-4bit          ← 5B / 2B active, fastest
#   mlx-community/aya-expanse-8b-4bit          ← multilingual-tuned alternative
#   mlx-community/Qwen2.5-7B-Instruct-4bit     ← solid non-Gemma fallback
DEFAULT_MODEL = os.environ.get(
    "TRANSLATE_MODEL",
    "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
)

SYSTEM_PROMPT = (
    "You are a real-time translator. Translate the following English text to "
    "Vietnamese. Output ONLY the translation. No explanations, no markdown, "
    "no conversational text."
)

MAX_NEW_TOKENS = 256


class _HarmonyFilter:
    """Stream-filter Gemma 4 / harmony 'channel' markers.

    Gemma 4 wraps its chain-of-thought in:
        <|channel>thought\n ... reasoning ... <channel|>\n<answer><|turn>
    We want to suppress the thought block and forward only the final answer,
    token-by-token, without buffering the whole response. Markers may span
    several tokens, so we match incrementally.
    """
    SOC = "<|channel>"
    EOC = "<channel|>"
    EOT = "<|turn>"

    def __init__(self):
        self._buf = ""
        self._state = "decide"        # decide | skip | emit | done
        self._tail = max(len(self.SOC), len(self.EOC), len(self.EOT))

    def feed(self, delta: str) -> str:
        self._buf += delta
        out: list[str] = []
        while True:
            if self._state == "decide":
                if self._buf.startswith(self.SOC):
                    self._buf = self._buf[len(self.SOC):]
                    self._state = "skip"
                    continue
                # Buffer is a strict prefix of SOC → wait for more tokens.
                if len(self._buf) < len(self.SOC) and self.SOC.startswith(self._buf):
                    break
                self._state = "emit"
                continue

            if self._state == "skip":
                idx = self._buf.find(self.EOC)
                if idx >= 0:
                    self._buf = self._buf[idx + len(self.EOC):].lstrip("\n ")
                    self._state = "emit"
                    continue
                # Keep tail around in case EOC straddles chunks.
                if len(self._buf) > self._tail:
                    self._buf = self._buf[-self._tail:]
                break

            if self._state == "emit":
                idx = self._buf.find(self.EOT)
                if idx >= 0:
                    out.append(self._buf[:idx])
                    self._buf = ""
                    self._state = "done"
                    break
                # Hold back a tail so a partial EOT marker doesn't leak.
                if len(self._buf) > self._tail:
                    out.append(self._buf[:-self._tail])
                    self._buf = self._buf[-self._tail:]
                break

            break   # "done"
        return "".join(out)

    def flush(self) -> str:
        if self._state == "emit" and self._buf:
            rest, self._buf = self._buf, ""
            return rest
        return ""


class TranslationEngine:
    def __init__(self, model_repo: str = DEFAULT_MODEL):
        print(f"[llm] loading model: {model_repo}")
        self._model_repo = model_repo
        self._model, self._tokenizer = load(model_repo)
        # Warm up the graph so the first real translation is snappy.
        try:
            for _ in self._generate_sync("Hello.", max_tokens=4):
                break
        except Exception as exc:
            print(f"[llm] warmup warning: {exc}")

    def _build_prompt(self, english: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": english.strip()},
        ]
        prompt = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        # Gemma 4 / harmony-format: seed an empty thought block so the model
        # skips chain-of-thought entirely. Saves ~seconds per translation.
        if "gemma-4" in self._model_repo.lower() or "<|channel>" in prompt:
            prompt += "<|channel>thought\n<channel|>\n"
        return prompt

    def _generate_sync(self, english: str, max_tokens: int = MAX_NEW_TOKENS):
        prompt = self._build_prompt(english)
        for resp in stream_generate(
            self._model, self._tokenizer, prompt=prompt, max_tokens=max_tokens
        ):
            # mlx-lm yields an object with a `.text` field (current API).
            text = getattr(resp, "text", None)
            if text is None and isinstance(resp, str):
                text = resp
            if text:
                yield text

    async def translate_stream(
        self,
        english: str,
        on_token: Callable[[str], None] | None = None,
    ) -> AsyncIterator[str]:
        """Yield Vietnamese token deltas. Also invokes `on_token` per delta."""
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[str | None] = asyncio.Queue()

        def producer():
            try:
                for delta in self._generate_sync(english):
                    loop.call_soon_threadsafe(q.put_nowait, delta)
            except Exception as exc:
                loop.call_soon_threadsafe(q.put_nowait, f"[translate error: {exc}]")
            finally:
                loop.call_soon_threadsafe(q.put_nowait, None)

        fut = loop.run_in_executor(None, producer)
        harmony = _HarmonyFilter()
        try:
            while True:
                raw = await q.get()
                if raw is None:
                    tail = harmony.flush()
                    if tail:
                        if on_token is not None:
                            on_token(tail)
                        yield tail
                    return
                visible = harmony.feed(raw)
                if not visible:
                    continue
                if on_token is not None:
                    on_token(visible)
                yield visible
        finally:
            await fut
