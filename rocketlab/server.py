"""Local web server for the RocketLab design platform (stdlib only)."""
from __future__ import annotations

import json
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import api
from .optimize import Problem, architectures, arch_label, optimize, trade_study

WEB = Path(__file__).parent / "web"
JOBS: dict = {}
_lock = threading.Lock()


def _run_job(jid, kind, body):
    job = JOBS[jid]
    try:
        design = api.design_from(body.get("design", {}))
        stage = api.stage_from(body.get("stage"))
        objective = body.get("objective", "payload" if stage else "isp_vac")
        bounds = {k: tuple(v) for k, v in (body.get("bounds") or {}).items()}
        if kind == "optimize":
            prob = Problem(design, objective=objective, stage=stage, bounds=bounds)
            r = optimize(prob, n_explore=int(body.get("n_explore", 128)), maxiter=int(body.get("maxiter", 30)))
            best = api.evaluate_json(api.clean(r.design.__dict__), body.get("stage"))
            job["result"] = api.clean({"record": r.record, "best": best, "history": r.history,
                                       "samples": [s for s in r.samples if "error" not in s],
                                       "evals": r.n_evals, "time": r.wall_time})
        else:
            kind_ = stage.kind if stage else "upper"
            archs = body.get("architectures") or architectures(kind_)
            job["total"] = len(archs)
            results = []
            for i, a in enumerate(archs):
                job["progress"] = f"{i}/{len(archs)}: {arch_label(a)}"
                results += trade_study(design, stage, [a], objective=objective, maxiter=int(body.get("maxiter", 20)),
                                       n_explore=int(body.get("n_explore", 96)), verbose=False, extra_bounds=bounds)
            results.sort(key=lambda r: (not r["feasible"], -r["objective"]))
            job["result"] = api.clean({"ranking": results})
        job["status"] = "done"
    except Exception as e:  # noqa: BLE001
        job["status"] = "error"
        job["error"] = f"{e!r}\n{traceback.format_exc()}"
    job["finished"] = time.time()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, payload, ctype="application/json"):
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        n = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        p = self.path.split("?")[0]
        try:
            if p in ("/", "/index.html"):
                return self._send(200, (WEB / "index.html").read_bytes(), "text/html; charset=utf-8")
            if p == "/api/meta":
                return self._send(200, api.meta_json())
            if p == "/api/validate":
                return self._send(200, api.validate_json())
            if p.startswith("/api/job/"):
                j = JOBS.get(p.rsplit("/", 1)[-1])
                if not j:
                    return self._send(404, {"error": "no such job"})
                return self._send(200, {k: v for k, v in j.items() if k != "thread"})
            return self._send(404, {"error": "not found"})
        except Exception as e:  # noqa: BLE001
            return self._send(500, {"error": repr(e), "trace": traceback.format_exc()})

    def do_POST(self):
        p = self.path
        try:
            body = self._body()
            if p == "/api/evaluate":
                return self._send(200, api.evaluate_json(body.get("design", {}), body.get("stage")))
            if p == "/api/sweep":
                return self._send(200, api.sweep_json(body["design"], body["var"], body["values"], body.get("stage")))
            if p in ("/api/optimize", "/api/trade"):
                jid = uuid.uuid4().hex[:10]
                JOBS[jid] = {"id": jid, "kind": p.rsplit("/", 1)[-1], "status": "running", "started": time.time(),
                             "progress": ""}
                t = threading.Thread(target=_run_job, args=(jid, JOBS[jid]["kind"], body), daemon=True)
                t.start()
                return self._send(200, {"job": jid})
            return self._send(404, {"error": "not found"})
        except Exception as e:  # noqa: BLE001
            return self._send(500, {"error": repr(e), "trace": traceback.format_exc()})


def serve(host="127.0.0.1", port=8765):
    from .perfmap import get_map
    print("Preparing thermochemistry maps (first run builds and caches them)...", flush=True)
    for ox, f in (("LOX", "LCH4"), ("LOX", "RP-1"), ("LOX", "LH2")):
        get_map(ox, f, verbose=True)
    srv = ThreadingHTTPServer((host, port), Handler)
    print(f"RocketLab design platform running at http://{host}:{port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
