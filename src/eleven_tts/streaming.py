"""Real-time Text-to-Speech over the ElevenLabs ``stream-input`` WebSocket.

Use this when the text itself arrives over time (an LLM reply, a live caption)
and audio should start before the text is complete. When the whole text is known
up front, :class:`~eleven_tts.client.TTSClient` is simpler.

One stream is one connection:

    client  {"text": " ", ...}      open the stream
    client  {"text": "Hello "}      repeated; every piece ends with a space
    client  {"text": ""}            no more text, generate what is buffered
    server  {"audio": "<base64>"}   repeated, while text is still being sent
    server  {"isFinal": true}       done

Sending and receiving run concurrently, so slow text never delays audio that is
already generated.

Only opening the connection is retried. Once text has been sent, a replay would
bill the same characters again and repeat audio the caller has already played,
so a mid-stream failure is raised and the caller decides.

``connect`` is injectable, so unit tests need neither a network nor a key.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterable, AsyncIterator, Awaitable, Callable, Iterable, Optional, Union
from urllib.parse import quote, urlencode

from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import ConnectionClosed

from .client import _validate_text
from .config import Settings
from .errors import (
    NetworkError,
    TTSError,
    ValidationError,
    classify_stream_message,
    classify_websocket_error,
)
from .logconf import get_logger
from .retry import call_with_retry_async

_log = get_logger(__name__)

DEFAULT_BASE_URL = "wss://api.elevenlabs.io"

# websockets caps a message at 1 MiB by default. A base64 chunk of uncompressed
# PCM can exceed that, which would abort the stream from our side.
_MAX_MESSAGE_BYTES = 16 * 1024 * 1024

# A safe place to cut incoming text: after whitespace, or after full-width
# punctuation, since Chinese has no spaces. ASCII punctuation alone is not a
# boundary: "3.14" can arrive as "3." + "14".
_BOUNDARY = re.compile(r"[\s。！？；：，、…」』）]")

TextSource = Union[str, Iterable[str], AsyncIterable[str]]


@dataclass(frozen=True)
class StreamResult:
    """What a finished stream produced."""

    path: Path
    bytes_written: int
    chunks: int
    first_audio_seconds: float


async def _iter_source(text: TextSource) -> AsyncIterator[str]:
    if isinstance(text, str):
        yield text
    elif hasattr(text, "__aiter__"):
        async for delta in text:  # type: ignore[union-attr]
            yield delta
    else:
        for delta in text:  # type: ignore[union-attr]
            yield delta


async def chunk_text(text: TextSource) -> AsyncIterator[str]:
    """Regroup arbitrary deltas (e.g. LLM tokens) into pieces safe to send.

    Never splits a word across two pieces, and ends each piece with the single
    space the API expects.
    """
    buffer = ""
    async for delta in _iter_source(text):
        buffer += delta
        cut = max((m.end() for m in _BOUNDARY.finditer(buffer)), default=0)
        piece, buffer = buffer[:cut].strip(), buffer[cut:]
        if piece:
            yield piece + " "
    if buffer.strip():
        yield buffer.strip() + " "


class StreamingTTSClient:
    """Text in, audio out, over one WebSocket per stream."""

    def __init__(
        self,
        settings: Settings,
        *,
        base_url: str = DEFAULT_BASE_URL,
        connect: Optional[Callable[..., Awaitable[Any]]] = None,
    ) -> None:
        self.settings = settings
        self._base_url = base_url.rstrip("/")
        self._connect = connect or ws_connect

    async def stream(
        self,
        text: TextSource,
        *,
        voice_id: Optional[str] = None,
        model_id: Optional[str] = None,
        output_format: Optional[str] = None,
        language_code: Optional[str] = None,
        chunk_length_schedule: Optional[list[int]] = None,
        inactivity_timeout: Optional[int] = None,
    ) -> AsyncIterator[bytes]:
        """Yield audio chunks as they are generated.

        ``text`` may be a string or a sync/async iterable of deltas. An exception
        raised by that iterable reaches the caller unchanged; every other failure
        is a typed :class:`TTSError`.

        If you stop iterating early, close the generator
        (``contextlib.aclosing``) so the connection is released promptly.
        """
        if isinstance(text, str):
            _validate_text(text)

        # Wait for the first piece before connecting: empty input never opens a
        # connection, and a slow first token doesn't use up the idle timeout.
        pieces = chunk_text(text)
        first = await anext(pieces, None)
        if first is None:
            raise ValidationError("Text is empty. Provide non-whitespace text to synthesize.")

        voice = voice_id or self.settings.voice_id
        params = {
            "model_id": model_id or self.settings.model_id,
            "output_format": output_format or self.settings.output_format,
            "language_code": language_code,
            "inactivity_timeout": inactivity_timeout,
        }
        query = urlencode({k: v for k, v in params.items() if v is not None})
        url = f"{self._base_url}/v1/text-to-speech/{quote(voice, safe='')}/stream-input?{query}"

        opening: dict[str, Any] = {"text": " "}
        if chunk_length_schedule:
            opening["generation_config"] = {"chunk_length_schedule": chunk_length_schedule}

        _log.info(
            "Opening stream",
            extra={
                "voice_id": voice,
                "model_id": params["model_id"],
                "format": params["output_format"],
            },
        )
        ws = await call_with_retry_async(
            lambda: self._open(url), max_retries=self.settings.max_retries
        )

        source_error: Optional[Exception] = None
        text_done_at: Optional[float] = None

        async def _send() -> None:
            nonlocal source_error, text_done_at
            try:
                await ws.send(json.dumps(opening))
                await ws.send(json.dumps({"text": first}))
                async for piece in pieces:
                    await ws.send(json.dumps({"text": piece}))
                await ws.send(json.dumps({"text": ""}))
                text_done_at = time.monotonic()
            except ConnectionClosed:
                pass  # the receiving side sees the same close and reports why
            except Exception as exc:  # the caller's text source failed
                source_error = exc
                await ws.close()

        sender = asyncio.create_task(_send())
        last_message_at = time.monotonic()
        got_audio = False
        try:
            while True:
                try:
                    raw = await asyncio.wait_for(ws.recv(), self.settings.request_timeout)
                except TimeoutError:
                    # Silence is normal while text is still arriving. It is a
                    # stall only once the server has everything it needs.
                    if text_done_at is None:
                        continue
                    quiet = time.monotonic() - max(text_done_at, last_message_at)
                    if quiet < self.settings.request_timeout:
                        continue
                    raise NetworkError(
                        f"No message for {self.settings.request_timeout:g}s after all text was sent."
                    ) from None
                except ConnectionClosed as exc:
                    if source_error is not None:
                        raise source_error
                    closed_normally = exc.rcvd is not None and exc.rcvd.code == 1000
                    if closed_normally and text_done_at is not None:
                        _log.warning("Stream closed without a final message")
                        break
                    raise classify_websocket_error(exc) from exc

                last_message_at = time.monotonic()
                message = _parse_message(raw)
                error = classify_stream_message(message)
                if error is not None:
                    raise error
                if message.get("audio"):
                    got_audio = True
                    yield _decode_audio(message["audio"])
                if message.get("isFinal"):
                    break
            if not got_audio:
                raise TTSError("The stream finished without returning any audio.")
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)
            await ws.close()

    async def _open(self, url: str) -> Any:
        try:
            return await self._connect(
                url,
                additional_headers={"xi-api-key": self.settings.api_key},
                open_timeout=self.settings.request_timeout,
                max_size=_MAX_MESSAGE_BYTES,
            )
        except Exception as exc:  # integration boundary: normalize every failure
            raise classify_websocket_error(exc) from exc

    async def stream_to_file(
        self, text: TextSource, out_path: str | Path, **kwargs: Any
    ) -> StreamResult:
        """Stream to ``out_path``. A failed stream never leaves a partial file there."""
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")

        started = time.monotonic()
        first_audio: Optional[float] = None
        total = chunks = 0
        try:
            with partial.open("wb") as fh:
                async with contextlib.aclosing(self.stream(text, **kwargs)) as audio:
                    async for chunk in audio:
                        if first_audio is None:
                            first_audio = time.monotonic() - started
                        fh.write(chunk)
                        total += len(chunk)
                        chunks += 1
            os.replace(partial, path)
        finally:
            partial.unlink(missing_ok=True)

        result = StreamResult(path, total, chunks, first_audio or 0.0)
        _log.info(
            "Wrote streamed audio",
            extra={
                "path": str(path),
                "bytes": total,
                "chunks": chunks,
                "first_audio_s": round(result.first_audio_seconds, 3),
            },
        )
        return result


def _parse_message(raw: str | bytes) -> dict[str, Any]:
    try:
        message = json.loads(raw)
    except ValueError as exc:
        raise TTSError("The server sent a message that is not valid JSON.") from exc
    if not isinstance(message, dict):
        raise TTSError("The server sent a message that is not a JSON object.")
    return message


def _decode_audio(data: str) -> bytes:
    try:
        return base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError, TypeError) as exc:
        raise TTSError("The server sent audio that is not valid base64.") from exc
