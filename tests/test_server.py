import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from openraven.server import App, Handler


@pytest.fixture(scope="module")
def base():
    Handler.app = App(None, threads=2)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        body = r.read()
        return r.status, r.headers.get("Content-Type"), body


def test_page_and_api(base):
    s, ct, body = get(base + "/")
    assert s == 200 and b"openraven" in body and ct.startswith("text/html")
    assert json.loads(get(base + "/api/health")[2])["ok"]
    d = json.loads(get(base + "/api/set?seed=5")[2])
    assert len(d["train"]) == 30 and d["tf"]["a_n"] == 3000
    f = json.loads(get(base + "/api/fit?seed=5")[2])
    assert f["correct"]["test"] >= 22
    assert json.loads(get(base + "/api/finals?seed=5")[2])
    s, ct, png = get(base + "/api/strip?id=" + d["test"][0]["id"])
    assert ct == "image/png" and png[:4] == b"\x89PNG"


def test_bad_requests(base):
    for path in ("/api/set?seed=-1", "/api/strip?id=../../etc/passwd", "/api/strip?id=nope/1/train"):
        with pytest.raises(urllib.error.HTTPError) as e:
            get(base + path)
        assert e.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as e:
        get(base + "/../pyproject.toml")
    assert e.value.code == 404


def test_training_job(base):
    pytest.importorskip("torch")
    job = json.loads(get(base + "/api/start?seed=5")[2])["job"]
    for _ in range(300):
        s = json.loads(get(base + "/api/job?job=" + job)[2])
        if s["state"] in ("done", "error"):
            break
        time.sleep(0.5)
    assert s["state"] == "done", s
    r = json.loads(get(base + f"/api/job?job={job}&result=1")[2])["result"]
    assert r["puzzles"] == 3000 and len(r["answers"]["test"]) == 24
    again = json.loads(get(base + "/api/start?seed=5")[2])["job"]  # the same seed is replayed, not retrained
    assert json.loads(get(base + "/api/job?job=" + again)[2])["state"] == "done"
