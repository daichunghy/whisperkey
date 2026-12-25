"""Runs the engine in a separate process.

Why: measured, `Engine.unload()` gives the VRAM back but not the RAM - the
process stays at ~670 MB (the allocator does not return its arena to the OS).
The only reliable way to actually give the memory back is to end the process.

The split: the parent holds the interface and the hotkeys (61 MB, always on);
the engine is born when you speak and dies when it goes idle. The process is
fired the moment recording starts, so model loading overlaps with speech.
"""

from __future__ import annotations

import multiprocessing as mp
import threading
import time
from dataclasses import asdict

from .config import Config
from .engine import Result
from .model_download import DownloadError


def _worker(conn, cfg_dict: dict) -> None:
    """Child process: load the model, wait for work. Exits when the pipe closes."""
    from .engine import Engine

    cfg = Config()
    for key, value in cfg_dict.items():
        if not key.startswith("_"):
            setattr(cfg, key, value)
    cfg.idle_unload_sec = 0  # unloading is handled by killing the process

    try:
        engine = Engine(cfg, on_state=lambda kind, text: conn.send(("state", kind, text)),
                        on_fallback=lambda warning: conn.send(("fallback", warning)))
        engine.load()
        conn.send(("ready", engine.backend))
    except DownloadError as exc:
        conn.send(("download_error", str(exc), str(exc.__cause__)))
        return
    except Exception as exc:
        conn.send(("fail", f"{exc}"))
        return

    while True:
        try:
            message = conn.recv()
        except (EOFError, OSError):
            return
        if message[0] == "quit":
            return
        if message[0] != "job":
            continue
        _, audio, language = message
        backend = engine.backend
        try:
            result = engine.transcribe(audio, language)
            reply = ("ok", result.text, result.language, result.audio_sec, result.elapsed,
                     result.segments)
        except Exception as exc:
            reply = ("fail", f"{exc}")
        if engine.backend != backend:
            conn.send(("backend", engine.backend))
        conn.send(reply)


def _join_worker(proc) -> None:
    proc.join(timeout=2.0)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=2.0)


class _StartCancelled(RuntimeError):
    """Raised internally when unload() or close() stops an in-progress startup."""


class EngineProxy:
    """Manages the child process: starts it on demand, ends it when idle."""

    def __init__(self, cfg: Config, on_state=None):
        self.cfg = cfg
        self.on_state = on_state or (lambda *a: None)
        self._proc: mp.Process | None = None
        self._conn = None
        self._backend = "idle"
        self._cpu_fallback = False
        self._lock = threading.RLock()
        # Separate fast lock so unload()/close() can interrupt startup while
        # start() holds _lock waiting for the child to load or download.
        self._state_lock = threading.Lock()
        self._starting = False
        self._starting_proc: mp.Process | None = None
        self._starting_conn = None
        self._stop_gen = 0
        self._closed = False
        self._last_use = 0.0
        self._stop = threading.Event()
        threading.Thread(target=self._idle_watch, daemon=True).start()

    # -- state

    @property
    def loaded(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    @property
    def backend(self) -> str:
        return self._backend if self.loaded else "idle"

    def _is_aborted(self, gen: int) -> bool:
        with self._state_lock:
            return self._stop_gen != gen

    def _abort_startup(self) -> tuple[bool, bool]:
        """Request cancellation of any startup in flight.

        Returns (was_starting, terminated_proc). Never acquires self._lock.
        """
        with self._state_lock:
            self._stop_gen += 1
            was_starting = self._starting
            proc, conn = self._starting_proc, self._starting_conn
            self._starting_proc = None
            self._starting_conn = None
        if proc is None:
            return was_starting, False
        try:
            if proc.is_alive():
                proc.terminate()
        except Exception:
            pass
        try:
            proc.join(timeout=2.0)
        except Exception:
            pass
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        return was_starting, True

    # -- lifecycle

    def start(self) -> None:
        """Start the process and wait for the model. No-op if it is already up."""
        with self._lock:
            with self._state_lock:
                if self._closed:
                    raise _StartCancelled("engine closed")
                gen = self._stop_gen
                self._starting = True
            proc = None
            parent = None
            try:
                if self.loaded:
                    self._last_use = time.time()
                    return
                self._teardown()
                if self._is_aborted(gen):
                    raise _StartCancelled("engine start cancelled")
                parent, child = mp.Pipe()
                cfg_dict = asdict(self.cfg)
                if self._cpu_fallback:
                    cfg_dict.update(device="cpu", compute_type="int8")
                proc = mp.Process(
                    target=_worker, args=(child, cfg_dict),
                    name="whisperkey-engine", daemon=True,
                )
                proc.start()
                child.close()
                with self._state_lock:
                    if self._stop_gen != gen:
                        aborted = True
                    else:
                        aborted = False
                        self._starting_proc, self._starting_conn = proc, parent
                if aborted:
                    parent.close()
                    if proc.is_alive():
                        proc.terminate()
                    _join_worker(proc)
                    raise _StartCancelled("engine start cancelled")
                try:
                    reply = self._receive(parent, starting_proc=proc, stop_gen=gen)
                except _StartCancelled:
                    self._cleanup_aborted_start(parent, proc)
                    raise
                except (EOFError, OSError, ValueError) as exc:
                    if self._is_aborted(gen):
                        self._cleanup_aborted_start(parent, proc)
                        raise _StartCancelled("engine start cancelled") from exc
                    parent.close()
                    _join_worker(proc)
                    raise RuntimeError(
                        f"the engine process died while loading the model (exit code {proc.exitcode})"
                    ) from exc
                if self._is_aborted(gen):
                    self._cleanup_aborted_start(parent, proc)
                    raise _StartCancelled("engine start cancelled")
                kind, payload = reply[:2]
                if kind != "ready":
                    parent.close()
                    proc.terminate()
                    if kind == "download_error":
                        print(f"[error] {payload}: {reply[2]}")
                        raise DownloadError(payload)
                    raise RuntimeError(payload)
                self._proc, self._conn, self._backend = proc, parent, payload
                self._last_use = time.time()
                # the child's own output never reaches the parent console; report the
                # backend here or a fallback to the CPU passes unnoticed
                print(f"[whisperkey] engine up: {payload} (pid {proc.pid})")
            finally:
                with self._state_lock:
                    if proc is not None and self._starting_proc is proc:
                        self._starting_proc = None
                        self._starting_conn = None
                    self._starting = False

    def _cleanup_aborted_start(self, parent, proc) -> None:
        try:
            parent.close()
        except Exception:
            pass
        try:
            if proc.is_alive():
                proc.terminate()
            proc.join(timeout=2.0)
        except Exception:
            pass

    def _receive(self, conn, *, starting_proc=None, stop_gen: int | None = None):
        while True:
            # On Windows the startup pipe can stay open even after the child exits.
            while starting_proc is not None and not conn.poll(0.1):
                if stop_gen is not None and self._is_aborted(stop_gen):
                    raise _StartCancelled("engine start cancelled")
                if not starting_proc.is_alive():
                    # The child may have sent an error just before it exited.
                    if not conn.poll():
                        raise EOFError("engine exited before sending a reply")
                    break
            if stop_gen is not None and self._is_aborted(stop_gen):
                raise _StartCancelled("engine start cancelled")
            reply = conn.recv()
            if stop_gen is not None and self._is_aborted(stop_gen):
                raise _StartCancelled("engine start cancelled")
            if reply[0] == "state":
                _, kind, message = reply
                print(f"[whisperkey] {message}", flush=True)
                self.on_state(kind, message)
                continue
            if reply[0] == "backend":
                self._backend = reply[1]
                continue
            if reply[0] != "fallback":
                return reply
            # Keep the fallback across idle process restarts.
            self._cpu_fallback = True
            self._backend = "cpu/int8"
            print(reply[1])

    def start_async(self) -> None:
        """Called when recording starts, so loading overlaps with speech."""
        if self.loaded:
            self._last_use = time.time()
            return
        threading.Thread(target=self._start_quiet, daemon=True).start()

    def _start_quiet(self) -> None:
        try:
            self.start()
        except _StartCancelled:
            return
        except DownloadError as exc:
            self.on_state("download_error", str(exc))
        except Exception as exc:
            print(f"[warning] could not start the engine: {exc}")

    def _teardown(self) -> None:
        if self._conn is not None:
            try:
                self._conn.send(("quit",))
            except Exception:
                pass
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
        if self._proc is not None:
            _join_worker(self._proc)
            self._proc = None
        self._backend = "idle"

    def unload(self) -> None:
        was_starting, terminated = self._abort_startup()
        if was_starting:
            if terminated:
                print("[whisperkey] engine process closed (memory returned)")
            return
        with self._lock:
            if self._proc is None:
                return
            self._teardown()
        print("[whisperkey] engine process closed (memory returned)")

    def _idle_watch(self) -> None:
        while not self._stop.wait(5.0):
            if self.cfg.keep_warm or self.cfg.idle_unload_sec <= 0:
                continue
            with self._lock:
                idle = self.loaded and (
                    time.time() - self._last_use > self.cfg.idle_unload_sec
                )
            if idle:
                self.unload()

    def close(self) -> None:
        self._stop.set()
        with self._state_lock:
            self._closed = True
        self.unload()

    # -- work

    def transcribe(self, audio, language: str | None = None) -> Result:
        lang = language if language is not None else self.cfg.language
        audio_sec = len(audio) / self.cfg.samplerate
        with self._lock:
            self.start()
            try:
                self._conn.send(("job", audio, lang))
                reply = self._receive(self._conn)
            except (EOFError, OSError) as exc:
                self._teardown()
                raise RuntimeError(f"the engine process died: {exc}") from exc
            self._last_use = time.time()
        if reply[0] != "ok":
            raise RuntimeError(reply[1])
        _, text, detected, _, elapsed, segments = reply
        return Result(text=text, language=detected, audio_sec=audio_sec,
                      elapsed=elapsed, segments=segments)
