"""Run the CPU fallback pipeline in a separate process."""

import os
import sys

if __name__ == "__main__":
    # Reserve the original stdout pipe for replies, including when native libraries print.
    _reply_stream = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr

import pickle  # noqa: E402
import struct  # noqa: E402
import subprocess  # noqa: E402
from concurrent.futures import Future  # noqa: E402
from contextlib import suppress  # noqa: E402
from importlib import import_module  # noqa: E402
from threading import Lock, Thread  # noqa: E402
from typing import BinaryIO  # noqa: E402

from tradelens import ask  # noqa: E402
from tradelens.config import load_config  # noqa: E402

START_METHOD = "spawn"
_FRAME_HEADER = struct.Struct(">I")
_pipeline: ask.Pipeline | None = None


def build_pipeline() -> ask.Pipeline:
    from tradelens import llm, spelling, tool

    cfg = load_config()
    return ask.Pipeline(
        cfg,
        llm.make_classifier(cfg, device="cpu")[0],
        llm.make_retriever(cfg, device="cpu"),
        generate=None,
        tool=tool.make_tool(cfg),
        correct=spelling.make_corrector(cfg),
    )


def _answer(factory: str, kwargs: dict, question: str, unavailable: str) -> ask.AskResult:
    global _pipeline
    if _pipeline is None:
        module, attr = factory.split(":", 1)
        _pipeline = getattr(import_module(module), attr)(**kwargs)
    return _pipeline.answer(question, unavailable=unavailable)


def _read_frame(stream: BinaryIO) -> bytes:
    header = stream.read(_FRAME_HEADER.size)
    if len(header) != _FRAME_HEADER.size:
        raise EOFError
    (size,) = _FRAME_HEADER.unpack(header)
    payload = stream.read(size)
    if len(payload) != size:
        raise EOFError
    return payload


def _encode_message(message: tuple) -> bytes:
    payload = pickle.dumps(message)
    return _FRAME_HEADER.pack(len(payload)) + payload


def _exchange(child: subprocess.Popen[bytes], request: tuple, reply: Future[tuple[str, ask.AskResult | str]]) -> None:
    assert child.stdin is not None and child.stdout is not None
    try:
        child.stdin.write(_encode_message(request))
        child.stdin.flush()
        response = pickle.loads(_read_frame(child.stdout))
    except Exception as exc:
        reply.set_exception(exc)
    else:
        reply.set_result(response)


def _serve(request_stream: BinaryIO, reply_stream: BinaryIO) -> None:
    while True:
        try:
            payload = _read_frame(request_stream)
        except EOFError:
            return
        try:
            request = pickle.loads(payload)
            response = _encode_message(("ok", _answer(*request)))
        except Exception as exc:
            response = _encode_message(("error", type(exc).__name__))
        try:
            reply_stream.write(response)
            reply_stream.flush()
        except BrokenPipeError:
            return


class CpuFallback:
    def __init__(
        self, factory: str = "tradelens.cpu_worker:build_pipeline", kwargs: dict | None = None, timeout_s: float = 300
    ):
        self.factory = factory
        self.started = False
        self._kwargs = dict(kwargs) if kwargs is not None else {}
        self._timeout_s = timeout_s
        self._child: subprocess.Popen[bytes] | None = None
        self._lock = Lock()

    def answer(self, question: str, unavailable: str) -> ask.AskResult | None:
        with self._lock:
            try:
                if self._child is None:
                    self._child = subprocess.Popen(
                        [sys.executable, "-m", "tradelens.cpu_worker"],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=None,
                        env=os.environ | {"PYTHONPATH": os.pathsep.join(p for p in sys.path if p)},
                    )
                    self.started = True
                request = (self.factory, self._kwargs, question, unavailable)
                reply: Future[tuple[str, ask.AskResult | str]] = Future()
                # Bound the entire exchange, including a blocked write or a partial reply.
                Thread(target=_exchange, args=(self._child, request, reply), daemon=True).start()
                status, result = reply.result(timeout=self._timeout_s)
            except Exception as exc:
                ask.log_exception("cpu_fallback", exc)
                self._stop_child()
                return None
            if status == "ok":
                return result
            # The worker sends only the exception type name, which is what log_exception reports.
            ask.log_exception("cpu_fallback", type(result, (Exception,), {})())
            return None

    def close(self) -> None:
        with self._lock:
            self._stop_child()

    def _stop_child(self) -> None:
        child = self._child
        self._child = None
        if child is not None:
            child.kill()
            child.wait()
            assert child.stdin is not None and child.stdout is not None
            with suppress(BrokenPipeError):
                child.stdin.close()
            child.stdout.close()


if __name__ == "__main__":
    _serve(sys.stdin.buffer, _reply_stream)
