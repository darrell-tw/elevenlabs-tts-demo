"""WebSocket streaming. Most tests use a fake connection; a few run a real
``websockets`` server on localhost to cover the handshake and close frames.
No API key and no internet access needed."""

import asyncio
import base64
import contextlib
import http
import json

import pytest
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosedError, ConnectionClosedOK
from websockets.frames import Close

from eleven_tts import cli
from eleven_tts.config import Settings
from eleven_tts.errors import (
    AuthenticationError,
    NetworkError,
    PermissionError,
    QuotaExceededError,
    RateLimitError,
    ServerError,
    TTSError,
    ValidationError,
    classify_stream_message,
    classify_websocket_error,
)
from eleven_tts.streaming import StreamingTTSClient, chunk_text


def audio_msg(data: bytes) -> dict:
    return {"audio": base64.b64encode(data).decode(), "isFinal": None}


FINAL = {"audio": None, "isFinal": True}


def closed(code, reason=""):
    cls = ConnectionClosedOK if code == 1000 else ConnectionClosedError
    return cls(Close(code, reason), None)


class FakeWS:
    """Replays ``script`` once the client has finished sending text.

    Items are message dicts, raw strings, or exceptions to raise. When the script
    runs out, recv() blocks, like a silent server.
    """

    def __init__(self, script=(), wait_for_text=True):
        self.script = list(script)
        self.sent = []
        self.closed = asyncio.Event()
        self.ready = asyncio.Event()
        if not wait_for_text:
            self.ready.set()

    async def send(self, raw):
        self.sent.append(json.loads(raw))
        if self.sent[-1]["text"] == "":
            self.ready.set()

    async def recv(self):
        ready = asyncio.create_task(self.ready.wait())
        gone = asyncio.create_task(self.closed.wait())
        try:
            await asyncio.wait({ready, gone}, return_when=asyncio.FIRST_COMPLETED)
            if self.closed.is_set():
                raise closed(1000)
            if not self.script:
                await gone
                raise closed(1000)
        finally:
            ready.cancel()
            gone.cancel()
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item if isinstance(item, str) else json.dumps(item)

    async def close(self):
        self.closed.set()


def settings(**kw):
    return Settings(api_key="test-key", **{"max_retries": 2, "request_timeout": 5.0, **kw})


def run(script, text="hello", *, wait_for_text=True, settings_kw=None, **kw):
    """Stream ``text`` against a scripted server; return (audio, ws, connect_calls)."""

    async def _go():
        ws = FakeWS(script, wait_for_text)
        calls = []

        async def connect(url, **options):
            calls.append((url, options))
            return ws

        client = StreamingTTSClient(settings(**(settings_kw or {})), connect=connect)
        out = [chunk async for chunk in client.stream(text, **kw)]
        return out, ws, calls

    return asyncio.run(_go())


def chunks_of(source):
    async def _go():
        return [c async for c in chunk_text(source)]

    return asyncio.run(_go())


@pytest.fixture
def no_backoff(monkeypatch):
    monkeypatch.setattr("eleven_tts.retry._backoff_delay", lambda *_: 0)


# --- chunking ---------------------------------------------------------------


def test_chunks_never_split_a_word():
    assert chunks_of(["Hel", "lo wor", "ld, pi is 3.", "14 ok"]) == [
        "Hello ", "world, pi is ", "3.14 ", "ok ",
    ]


def test_chinese_is_sent_at_full_width_punctuation():
    assert chunks_of(["第一", "步，決定", "了一切。", "下一句"]) == ["第一步， ", "決定了一切。 ", "下一句 "]


def test_blank_deltas_are_not_sent():
    assert chunks_of(["", "  ", "\n", "hi"]) == ["hi "]


# --- protocol ---------------------------------------------------------------


def test_message_sequence_and_audio():
    out, ws, calls = run([audio_msg(b"foo"), audio_msg(b"bar"), FINAL], ["Hello ", "there"])
    assert out == [b"foo", b"bar"]
    assert ws.sent == [{"text": " "}, {"text": "Hello "}, {"text": "there "}, {"text": ""}]
    assert ws.closed.is_set()
    assert len(calls) == 1


def test_url_and_key_header():
    _, _, calls = run(
        [audio_msg(b"x"), FINAL],
        voice_id="a/b",
        model_id="m",
        output_format="pcm_16000",
        language_code="zh",
        inactivity_timeout=60,
    )
    url, options = calls[0]
    assert url == (
        "wss://api.elevenlabs.io/v1/text-to-speech/a%2Fb/stream-input"
        "?model_id=m&output_format=pcm_16000&language_code=zh&inactivity_timeout=60"
    )
    assert options["additional_headers"] == {"xi-api-key": "test-key"}
    assert "test-key" not in url


def test_chunk_schedule_goes_in_the_opening_message():
    _, ws, _ = run([audio_msg(b"x"), FINAL], chunk_length_schedule=[50, 120])
    assert ws.sent[0] == {"text": " ", "generation_config": {"chunk_length_schedule": [50, 120]}}


def test_audio_is_yielded_while_text_is_still_arriving():
    async def _go():
        ws = FakeWS([audio_msg(b"early"), FINAL], wait_for_text=False)
        release = asyncio.Event()

        async def text():
            yield "first "
            await release.wait()  # only set after audio has been received
            yield "second"

        async def connect(url, **_):
            return ws

        stream = StreamingTTSClient(settings(), connect=connect).stream(text())
        async with contextlib.aclosing(stream):
            assert await asyncio.wait_for(anext(stream), 2) == b"early"
            assert {"text": ""} not in ws.sent
            release.set()

    asyncio.run(_go())


def test_normal_close_without_final_message_is_accepted():
    out, _, _ = run([audio_msg(b"x"), closed(1000)])
    assert out == [b"x"]


# --- failures ---------------------------------------------------------------


@pytest.mark.parametrize("text", ["", "  ", [], ["", " \n"]])
def test_empty_text_never_connects(text):
    async def connect(url, **_):
        raise AssertionError("should not connect")

    async def _go():
        async for _ in StreamingTTSClient(settings(), connect=connect).stream(text):
            pass

    with pytest.raises(ValidationError):
        asyncio.run(_go())


@pytest.mark.parametrize(
    "script, wait_for_text, expected",
    [
        ([{"error": "quota_exceeded", "message": "…", "code": 1008}], True, QuotaExceededError),
        ([audio_msg(b"x"), closed(1011, "internal")], True, ServerError),
        ([audio_msg(b"x"), closed(1000)], False, NetworkError),  # closed before all text was sent
        ([FINAL], True, TTSError),  # finished with no audio
        (["not json"], True, TTSError),
        (["[]"], True, TTSError),
        ([{"audio": "%%%"}], True, TTSError),
    ],
)
def test_stream_failures_are_typed(script, wait_for_text, expected):
    async def slow():
        yield "one "
        if not wait_for_text:
            await asyncio.sleep(30)

    with pytest.raises(expected):
        run(script, slow(), wait_for_text=wait_for_text)


def test_silent_server_times_out():
    with pytest.raises(NetworkError, match="after all text was sent"):
        run([], settings_kw={"request_timeout": 0.05})


def test_slow_text_is_not_a_timeout():
    async def slow():
        yield "one "
        await asyncio.sleep(0.2)
        yield "two"

    out, _, _ = run([audio_msg(b"x"), FINAL], slow(), settings_kw={"request_timeout": 0.05})
    assert out == [b"x"]


def test_text_source_error_reaches_caller_unchanged():
    async def broken():
        yield "one "
        raise RuntimeError("LLM failed")

    with pytest.raises(RuntimeError, match="LLM failed"):
        run([], broken())


def test_connect_is_retried_then_succeeds(no_backoff):
    async def _go():
        attempts = 0

        async def connect(url, **_):
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise OSError("refused")
            return FakeWS([audio_msg(b"ok"), FINAL])

        client = StreamingTTSClient(settings(), connect=connect)
        return [c async for c in client.stream("hi")], attempts

    assert asyncio.run(_go()) == ([b"ok"], 3)


def test_mid_stream_failure_is_not_retried():
    async def _go():
        attempts = 0

        async def connect(url, **_):
            nonlocal attempts
            attempts += 1
            return FakeWS([audio_msg(b"x"), closed(1011)])

        with pytest.raises(ServerError):
            async for _ in StreamingTTSClient(settings(), connect=connect).stream("hi"):
                pass
        return attempts

    assert asyncio.run(_go()) == 1


@pytest.mark.parametrize(
    "code, reason, expected, retryable",
    [
        (1008, "invalid_api_key", AuthenticationError, False),
        (1008, "This request exceeds your quota", QuotaExceededError, False),
        (1008, "concurrent_limit_exceeded", RateLimitError, True),
        (1008, "insufficient_credits", QuotaExceededError, False),
        (1008, "authorization_error: voice_access_denied", PermissionError, False),
        (1008, "service_unavailable", ServerError, True),
        (1008, "input_timeout_exceeded", NetworkError, True),
        (1008, "voice does not exist", ValidationError, False),
        (1011, "", ServerError, True),
        (1006, "", NetworkError, True),
        (4999, "?", TTSError, False),
    ],
)
def test_close_frames_are_classified(code, reason, expected, retryable):
    err = classify_websocket_error(closed(code, reason))
    assert type(err) is expected
    assert err.retryable is retryable


def test_connection_lost_without_a_close_frame():
    assert isinstance(classify_websocket_error(ConnectionClosedError(None, None)), NetworkError)


def test_rest_style_error_body_is_recognised():
    detail = {"type": "not_found", "code": "voice_not_found", "message": "No such voice."}
    err = classify_stream_message({"detail": detail})
    assert "voice_not_found: No such voice." in str(err)


def test_audio_messages_are_not_errors():
    assert classify_stream_message(audio_msg(b"x")) is None
    assert classify_stream_message(FINAL) is None


# --- files and CLI ----------------------------------------------------------


def fake_client(script):
    async def connect(url, **_):
        return FakeWS(script)

    return StreamingTTSClient(settings(), connect=connect)


def test_stream_to_file(tmp_path):
    out = tmp_path / "nested" / "a.mp3"
    client = fake_client([audio_msg(b"foo"), audio_msg(b"bar"), FINAL])
    result = asyncio.run(client.stream_to_file("hi", out))
    assert out.read_bytes() == b"foobar"
    assert (result.bytes_written, result.chunks) == (6, 2)
    assert list(out.parent.iterdir()) == [out]


def test_failed_stream_keeps_the_existing_file(tmp_path):
    out = tmp_path / "a.mp3"
    out.write_bytes(b"old")
    with pytest.raises(ServerError):
        asyncio.run(fake_client([audio_msg(b"x"), closed(1011)]).stream_to_file("hi", out))
    assert out.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [out]


@pytest.fixture
def cli_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-key")

    def use(script):
        monkeypatch.setattr(cli, "StreamingTTSClient", lambda _settings: fake_client(script))

    return use


def test_cli_writes_a_file(cli_env, tmp_path, capsys):
    cli_env([audio_msg(b"abc"), FINAL])
    assert cli.main(["stream", "hi", "--out", "s.mp3"]) == 0
    assert (tmp_path / "s.mp3").read_bytes() == b"abc"
    assert "3 bytes in 1 chunks" in capsys.readouterr().out


def test_cli_reads_stdin_and_writes_only_audio_to_stdout(cli_env, monkeypatch, tmp_path, capfdbinary):
    cli_env([audio_msg(b"\xff\xfb"), FINAL])
    source = tmp_path / "in.txt"
    source.write_text("你好，世界", encoding="utf-8")
    with source.open() as fh:
        monkeypatch.setattr("sys.stdin", fh)
        assert cli.main(["stream", "-", "--out", "-"]) == 0
    assert capfdbinary.readouterr().out == b"\xff\xfb"


def test_cli_reports_typed_errors(cli_env, capsys):
    cli_env([{"error": "invalid_api_key", "message": "bad key"}])
    assert cli.main(["stream", "hi"]) == 1
    assert "Error (AuthenticationError)" in capsys.readouterr().err


# --- real sockets on localhost ----------------------------------------------


def against_server(handler, process_request=None):
    async def _go():
        async with serve(handler, "127.0.0.1", 0, process_request=process_request) as server:
            port = server.sockets[0].getsockname()[1]
            client = StreamingTTSClient(
                settings(max_retries=0), base_url=f"ws://127.0.0.1:{port}"
            )
            return b"".join([c async for c in client.stream("Hello there.")])

    return asyncio.run(_go())


@pytest.fixture(autouse=True)
def _no_proxy(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")


def test_real_socket_round_trip():
    seen = {}

    async def handler(ws):
        seen["key"] = ws.request.headers["xi-api-key"]
        seen["path"] = ws.request.path
        async for raw in ws:
            if json.loads(raw)["text"] == "":
                # Over websockets' 1 MiB default, as large PCM chunks can be.
                await ws.send(json.dumps(audio_msg(b"\0" * 2_000_000)))
                await ws.send(json.dumps(FINAL))

    assert len(against_server(handler)) == 2_000_000
    assert seen["key"] == "test-key"
    assert seen["path"].endswith(
        "/stream-input?model_id=eleven_multilingual_v2&output_format=mp3_44100_128"
    )


@pytest.mark.parametrize(
    "status, expected",
    [(401, AuthenticationError), (403, PermissionError), (429, RateLimitError), (503, ServerError)],
)
def test_real_handshake_rejection_uses_the_http_mapping(status, expected):
    def reject(connection, request):
        return connection.respond(http.HTTPStatus(status), "no\n")

    async def handler(ws):  # pragma: no cover - never reached
        pass

    with pytest.raises(expected):
        against_server(handler, reject)


def test_real_close_frame_reason_is_reported():
    async def handler(ws):
        await ws.close(1008, "quota_exceeded")

    with pytest.raises(QuotaExceededError):
        against_server(handler)
