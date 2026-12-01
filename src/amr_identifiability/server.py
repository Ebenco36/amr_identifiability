"""A local server for the explorer: the Data tab runs on large tables here, not in the browser.

    amr-mdag serve --data ECU=data/ecu.csv --data Stanford=data/stanford.parquet

Serves the explorer page and a small JSON API. Tables are read by this process from the paths
given at start-up; the page only ever receives column summaries and results, never rows.
The server listens on 127.0.0.1 only, answers only requests whose Host is that address, and
requires the access token it prints (the page it serves carries the token), so other web pages
and other machines cannot use it.

API (every request needs the header X-MG-Token):
    GET  /api/status                  version, whether R with dagitty is available, the tables
    GET  /api/tables/<name>           rows and a summary of each column (share empty, distinct values)
    POST /api/jobs                    start a check: {table, graph, mapping, cluster, by, target, ...}
    GET  /api/jobs/<id>               state, stage, progress (0-1), and the result when done
    POST /api/jobs/<id>/cancel        stop a running check
"""

from __future__ import annotations

import json
import secrets
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from amr_identifiability import __version__

MAX_BODY = 5_000_000


def clean(value):
    """JSON-safe: NaN and infinity become null, numpy scalars become Python numbers."""
    import math

    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        value = value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def read_table(path: Path):
    """A CSV, TSV, parquet file, or processed folder, as text columns (pandas DataFrame)."""
    import pandas as pd

    path = Path(path)
    if path.is_dir():
        from amr_identifiability import analysis_table

        frame = analysis_table.load(path)
        for c in frame.columns:
            if c.endswith("_star"):
                frame[c] = frame[c].astype("Int64")
        return frame.astype("string")
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path).astype("string")
    sep = "\t" if path.suffix.lower() in (".tsv", ".tab") else ","
    return pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)


def graph_from_payload(payload: dict):
    """An MGraph from the page's graph: {nodes: [{id, latent}], edges: [[a, b]], name}."""
    from amr_identifiability.mgraph import MGraph

    nodes = [n["id"] if isinstance(n, dict) else n for n in payload.get("nodes", [])]
    latent = [n["id"] for n in payload.get("nodes", []) if isinstance(n, dict) and n.get("latent")]
    return MGraph([tuple(e) for e in payload.get("edges", [])], latent=latent, nodes=nodes, name=payload.get("name", ""))


class Job:
    def __init__(self, request: dict) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.request = request
        self.state = "queued"
        self.stage = "Waiting"
        self.progress = 0.0
        self.result = None
        self.error = None
        self.cancel = threading.Event()
        self.started = time.time()

    def view(self, full: bool = True) -> dict:
        out = {"id": self.id, "state": self.state, "stage": self.stage, "progress": self.progress,
               "seconds": round(time.time() - self.started, 1)}
        if self.error:
            out["error"] = self.error
        if full and self.result is not None:
            out["result"] = self.result
        return out


class Backend:
    """Tables, jobs and the work itself; independent of HTTP so it can be tested directly."""

    def __init__(self, tables: dict[str, Path], workers: int = 1) -> None:
        self.paths = {name: Path(p) for name, p in tables.items()}
        for name, p in self.paths.items():
            if not p.exists():
                raise FileNotFoundError(f"table {name}: {p} does not exist")
        self._frames: dict[str, object] = {}
        self._lock = threading.Lock()
        self.jobs: dict[str, Job] = {}
        self.pool = ThreadPoolExecutor(max_workers=workers)

    def frame(self, name: str):
        if name not in self.paths:
            raise KeyError(f"no table called {name}")
        with self._lock:
            if name not in self._frames:
                self._frames[name] = read_table(self.paths[name])
            return self._frames[name]

    def status(self) -> dict:
        from amr_identifiability.dagitty_bridge import dagitty_available

        return {"version": __version__, "dagitty": dagitty_available(),
                "tables": [{"name": n, "file": p.name} for n, p in sorted(self.paths.items())]}

    def table(self, name: str) -> dict:
        from amr_identifiability.backend import summarise

        frame = self.frame(name)
        return {"name": name, "rows": len(frame), "columns": summarise(frame)}

    def submit(self, request: dict) -> Job:
        for key in ("table", "graph"):
            if key not in request:
                raise ValueError(f"the request needs {key}")
        self.frame(request["table"])  # fail now if the table cannot be read
        job = Job(request)
        self.jobs[job.id] = job
        self.pool.submit(self._run, job)
        return job

    def _run(self, job: Job) -> None:
        from amr_identifiability.backend import Cancelled, prepare, run_check

        r = job.request
        job.state = "running"
        try:
            graph = graph_from_payload(r["graph"])
            prepared = prepare(graph, self.frame(r["table"]), r.get("mapping"), cluster=r.get("cluster"), by=r.get("by"))

            def progress(stage, share):
                job.stage, job.progress = stage, round(float(share), 4)

            job.result = run_check(prepared, target=r.get("target"), alpha=float(r.get("alpha", 0.05)),
                                   permutations=int(r.get("permutations", 999)), bootstrap=int(r.get("bootstrap", 200)),
                                   one_per_cluster=bool(r.get("onePerCluster", True)), seed=int(r.get("seed", 0)),
                                   progress=progress, cancelled=job.cancel.is_set)
            job.result["table"] = r["table"]
            job.state, job.progress, job.stage = "done", 1.0, "Done"
        except Cancelled:
            job.state, job.stage = "cancelled", "Stopped"
        except Exception as exc:  # reported to the page; the server keeps running
            job.state, job.error = "error", f"{type(exc).__name__}: {exc}"
            job.stage = "Failed"
            traceback.print_exc()


def make_handler(backend: Backend, page: str, token: str, port_ref: list):
    class Handler(BaseHTTPRequestHandler):
        server_version = "amr-mdag"

        def log_message(self, fmt, *args):  # quiet: no request lines (they could name tables)
            pass

        def _host_ok(self) -> bool:
            host = (self.headers.get("Host") or "").lower()
            return host in {f"127.0.0.1:{port_ref[0]}", f"localhost:{port_ref[0]}"}

        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, data) -> None:
            self._send(status, json.dumps(clean(data), allow_nan=False, default=str).encode(), "application/json")

        def _guard(self) -> bool:
            if not self._host_ok():
                self._json(HTTPStatus.FORBIDDEN, {"error": "wrong host"})
                return False
            if self.path.startswith("/api/") and not secrets.compare_digest(self.headers.get("X-MG-Token", ""), token):
                self._json(HTTPStatus.UNAUTHORIZED, {"error": "missing or wrong token"})
                return False
            return True

        def do_GET(self):
            if not self._guard():
                return
            path = urlparse(self.path).path
            try:
                if path in ("/", "/index.html"):
                    return self._send(HTTPStatus.OK, page.encode(), "text/html; charset=utf-8")
                if path == "/api/status":
                    return self._json(HTTPStatus.OK, backend.status())
                if path.startswith("/api/tables/"):
                    return self._json(HTTPStatus.OK, backend.table(unquote(path[len("/api/tables/"):])))
                if path.startswith("/api/jobs/"):
                    job = backend.jobs.get(path[len("/api/jobs/"):])
                    if not job:
                        return self._json(HTTPStatus.NOT_FOUND, {"error": "no such job"})
                    return self._json(HTTPStatus.OK, job.view())
                return self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            except (KeyError, ValueError, FileNotFoundError) as exc:
                return self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc).strip("'\"")})

        def do_POST(self):
            if not self._guard():
                return
            path = urlparse(self.path).path
            if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
                return self._json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "send JSON"})
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                return self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "request too large"})
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                if path == "/api/jobs":
                    return self._json(HTTPStatus.ACCEPTED, backend.submit(body).view(full=False))
                if path.startswith("/api/jobs/") and path.endswith("/cancel"):
                    job = backend.jobs.get(path[len("/api/jobs/"):-len("/cancel")])
                    if not job:
                        return self._json(HTTPStatus.NOT_FOUND, {"error": "no such job"})
                    job.cancel.set()
                    return self._json(HTTPStatus.OK, job.view(full=False))
                return self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            except (KeyError, ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
                return self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc).strip("'\"")})

    return Handler


def explorer_page(token: str) -> str:
    """The explorer, with the server's address and token for the Data tab."""
    from amr_identifiability.viz import Explorer

    html = Explorer().html()
    config = json.dumps({"token": token, "api": "/api"}).replace("<", "\\u003c")
    return html.replace("</head>", f'<script id="mg-server" type="application/json">{config}</script>\n</head>', 1)


def serve(tables: dict[str, Path], port: int = 8800, open_browser: bool = False, token: str | None = None,
          ready: threading.Event | None = None):
    token = token or secrets.token_urlsafe(24)
    backend = Backend(tables)
    port_ref = [port]
    page = explorer_page(token)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(backend, page, token, port_ref))
    port_ref[0] = httpd.server_address[1]
    url = f"http://127.0.0.1:{port_ref[0]}/"
    print(f"Serving the explorer at {url}  (this computer only; Ctrl-C stops it)")
    print(f"Tables: {', '.join(sorted(tables)) or 'none'}")
    if open_browser:
        import webbrowser

        webbrowser.open(url)
    if ready is not None:
        ready.port, ready.token, ready.httpd = port_ref[0], token, httpd
        ready.set()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        backend.pool.shutdown(wait=False, cancel_futures=True)
