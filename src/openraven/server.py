"""The demo's web server: the page, the puzzles' pictures, the rule learner, and a queue of live transformer trainings.

Standard library only. The transformer trains in a child process (``python -m
openraven.transformer``), one at a time, so that its processor time is its own and a
busy server queues visitors instead of slowing everyone down.

API (all GET, JSON unless noted):

    /api/health                      {"ok": true, "source": ..., "transformer": bool}
    /api/set?seed=N                  the 30 / 24 / 24 puzzles of a seed, and the transformer's settings
    /api/fit?seed=N                  the rule learner on that seed: rules, answers, ablations, timing
    /api/finals?seed=N               articulated rules (first-order logic) for solved test puzzles
    /api/strip?id=ID                 PNG: the 16 panels of a puzzle side by side, 160 px each
    /api/start?seed=N                queue a transformer training -> {"job": id}
    /api/job?job=ID[&result=1]       its state: queued (with place), running (step, steps, cpu), done, error
"""

from __future__ import annotations

import argparse
import collections
import functools
import importlib.util
import json
import mimetypes
import subprocess
import sys
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlparse

from .demo import DemoSet, finals, fit_summary, open_source
from .render import strip_png

WEB = Path(__file__).parent / "web"
MAX_SEED = 1_000_000


class Jobs:
    """Transformer trainings, one at a time, each in its own process. Results are kept per seed."""

    def __init__(self, data: Optional[str], threads: int = 4, max_queue: int = 32, timeout: float = 900):
        self.data, self.threads, self.max_queue, self.timeout = data, threads, max_queue, timeout
        self.lock = threading.Lock()
        self.wake = threading.Condition(self.lock)
        self.queue: collections.deque[str] = collections.deque()
        self.jobs: dict[str, dict] = {}
        self.results: dict[int, dict] = {}
        threading.Thread(target=self._worker, daemon=True, name="trainer").start()

    def start(self, seed: int) -> str:
        with self.lock:
            for jid, j in self.jobs.items():  # someone is already training this seed: share it
                if j["seed"] == seed and j["state"] in ("queued", "running"):
                    return jid
            if seed not in self.results and len(self.queue) >= self.max_queue:
                raise OverflowError("the queue is full; try again in a few minutes")
            jid = uuid.uuid4().hex[:12]
            job = {"seed": seed, "state": "queued", "phase": "", "step": 0, "steps": 0, "elapsed": 0.0,
                   "created": time.time()}
            if seed in self.results:  # trained before: replay the stored run
                job.update(state="done", result=self.results[seed], cached=True)
            else:
                self.queue.append(jid)
                self.wake.notify()
            self.jobs[jid] = job
            self._prune()
            return jid

    def status(self, jid: str, result: bool = False) -> Optional[dict]:
        with self.lock:
            j = self.jobs.get(jid)
            if j is None:
                return None
            out = {k: v for k, v in j.items() if k != "result" and k != "proc"}
            if j["state"] == "queued":
                out["place"] = list(self.queue).index(jid) + 1
            if result and "result" in j:
                out["result"] = j["result"]
            return out

    def _prune(self) -> None:
        old = [k for k, j in self.jobs.items() if j["state"] in ("done", "error")]
        for k in old[:-200]:
            del self.jobs[k]

    def _worker(self) -> None:
        while True:
            with self.lock:
                while not self.queue:
                    self.wake.wait()
                jid = self.queue.popleft()
                job = self.jobs[jid]
                job.update(state="running", phase="starting", started=time.time())
            try:
                result = self._run(job)
                with self.lock:
                    self.results[job["seed"]] = result
                    job.update(state="done", result=result)
            except Exception as e:  # noqa: BLE001 - a failed training is reported, not fatal
                with self.lock:
                    job.update(state="error", error=str(e) or type(e).__name__)

    def _run(self, job: dict) -> dict:
        cmd = [sys.executable, "-m", "openraven.transformer", "--seed", str(job["seed"]), "--threads", str(self.threads)]
        if self.data:
            cmd += ["--data", self.data]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        killer = threading.Timer(self.timeout, proc.kill)
        killer.start()
        result = None
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                msg = json.loads(line)
                if "result" in msg:
                    result = msg["result"]
                else:
                    with self.lock:
                        job.update({k: msg[k] for k in ("phase", "step", "steps", "elapsed", "cpu", "loss") if k in msg})
            proc.wait()
        finally:
            killer.cancel()
        if proc.returncode != 0 or result is None:
            err = (proc.stderr.read() if proc.stderr else "").strip().splitlines()
            raise RuntimeError(err[-1] if err else f"the training stopped (exit code {proc.returncode})")
        return result


class App:
    def __init__(self, data: Optional[str], threads: int = 4):
        self.data = data
        self.src = open_source(data)
        self.has_torch = importlib.util.find_spec("torch") is not None
        self.jobs = Jobs(data, threads) if self.has_torch else None
        self.threads = threads
        self.started = time.time()

    @functools.lru_cache(maxsize=64)
    def demo(self, seed: int) -> DemoSet:
        return DemoSet.build(self.src, seed)

    @functools.lru_cache(maxsize=64)
    def fit(self, seed: int) -> dict:
        return fit_summary(self.demo(seed))

    @functools.lru_cache(maxsize=64)
    def finals(self, seed: int) -> list:
        return finals(self.demo(seed))

    @functools.lru_cache(maxsize=1024)
    def strip(self, pid: str) -> bytes:
        return strip_png(self.src.load(pid).images())

    @functools.cached_property
    def tf_settings(self) -> dict:
        from .transformer import Config

        cfg = Config(threads=self.threads)
        out = {"layers": cfg.layers, "heads": cfg.heads, "width": cfg.width, "steps": cfg.steps,
               "a_n": 3000, "threads": cfg.threads, "device": "cpu", "available": self.has_torch}
        if self.has_torch:
            import torch

            from .transformer import build, params

            out.update(params=params(build(cfg)), framework=f"torch {torch.__version__}")
        return out


def _seed(q: dict) -> int:
    s = int(q.get("seed", ["1"])[0])
    if not 0 <= s < MAX_SEED:
        raise ValueError("seed out of range")
    return s


class Handler(BaseHTTPRequestHandler):
    app: App
    server_version = "openraven"

    def log_message(self, fmt, *args):  # quieter than the default
        if "/api/job" not in (args[0] if args else ""):
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _send(self, body: bytes, ctype: str, status: int = 200, cache: bool = False) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "public, max-age=86400" if cache else "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, status: int = 200) -> None:
        self._send(json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

    def do_GET(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        q = parse_qs(url.query)
        try:
            if url.path.startswith("/api/"):
                return self._api(url.path[5:], q)
            return self._static(url.path)
        except (KeyError, ValueError, FileNotFoundError) as e:
            return self._json({"error": f"bad request: {e}"}, HTTPStatus.BAD_REQUEST)
        except OverflowError as e:
            return self._json({"error": str(e)}, HTTPStatus.SERVICE_UNAVAILABLE)

    def _api(self, name: str, q: dict) -> None:
        app = self.app
        if name == "health":
            return self._json({"ok": True, "source": app.src.name, "transformer": app.has_torch,
                               "uptime": round(time.time() - app.started, 1)})
        if name == "set":
            d = app.demo(_seed(q)).describe()
            d["tf"] = app.tf_settings
            d["source"] = app.src.name
            return self._json(d)
        if name == "fit":
            return self._json(app.fit(_seed(q)))
        if name == "finals":
            return self._json(app.finals(_seed(q)))
        if name == "strip":
            return self._send(app.strip(q["id"][0]), "image/png", cache=True)
        if name == "start":
            if app.jobs is None:
                return self._json({"error": "the transformer needs PyTorch: pip install 'openraven[transformer]'"},
                                  HTTPStatus.SERVICE_UNAVAILABLE)
            return self._json({"job": app.jobs.start(_seed(q))})
        if name == "job":
            s = app.jobs.status(q["job"][0], "result" in q) if app.jobs else None
            return self._json(s) if s else self._json({"error": "no such job"}, HTTPStatus.NOT_FOUND)
        return self._json({"error": "no such endpoint"}, HTTPStatus.NOT_FOUND)

    def _static(self, path: str) -> None:
        rel = path.lstrip("/") or "index.html"
        f = (WEB / rel).resolve()
        if not f.is_relative_to(WEB.resolve()) or not f.is_file():
            return self._send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
        ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype.endswith("javascript"):
            ctype += "; charset=utf-8"
        self._send(f.read_bytes(), ctype)


def serve(host: str = "127.0.0.1", port: int = 8000, data: Optional[str] = None, threads: int = 4) -> None:
    Handler.app = App(data, threads)
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"openraven: serving on http://{host}:{port}/  (puzzles: {Handler.app.src.name})", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Serve the openraven demo.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--data", default=None, help="a RAVEN-format dataset directory (default: generated puzzles)")
    ap.add_argument("--threads", type=int, default=4, help="processor threads for each transformer training")
    a = ap.parse_args(argv)
    serve(a.host, a.port, a.data, a.threads)


if __name__ == "__main__":
    main()
