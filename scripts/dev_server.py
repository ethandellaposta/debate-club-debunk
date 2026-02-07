#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def _ensure_fastapi_importable() -> None:
    try:
        import fastapi as _fastapi  # noqa: F401
        return
    except Exception:
        pass

    vpy = ROOT / ".venv" / "bin" / "python"
    if vpy.exists() and vpy.is_file() and Path(sys.executable).resolve() != vpy.resolve():
        os.execv(str(vpy), [str(vpy), *sys.argv])


_ensure_fastapi_importable()

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles


def _resolve_under_root(p: str | None, default: Path) -> Path:
    if p is None or str(p).strip() == "":
        return default
    pp = Path(p)
    if not pp.is_absolute():
        pp = (ROOT / pp).resolve()
    else:
        pp = pp.resolve()
    if ROOT not in pp.parents and pp != ROOT:
        raise ValueError("Path must be within repo")
    return pp


@dataclass
class Job:
    id: str
    created_at: float
    status: str
    args: dict[str, Any]
    job_dir: Path
    publish: bool
    pid: int | None = None
    exit_code: int | None = None
    ended_at: float | None = None
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=2500))


class JobRunner:
    def __init__(self, serve_output_dir: Path, defaults: dict[str, Any]) -> None:
        self.serve_output_dir = serve_output_dir
        self.defaults = defaults
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()
        self.publish_lock = threading.Lock()

    def list_jobs(self) -> list[dict[str, Any]]:
        with self.lock:
            out: list[dict[str, Any]] = []
            for j in sorted(self.jobs.values(), key=lambda x: x.created_at, reverse=True):
                out.append(
                    {
                        "id": j.id,
                        "created_at": j.created_at,
                        "status": j.status,
                        "pid": j.pid,
                        "exit_code": j.exit_code,
                        "publish": bool(j.publish),
                        "job_dir": str(j.job_dir),
                    }
                )
            return out

    def get_job(self, job_id: str) -> Job:
        with self.lock:
            j = self.jobs.get(job_id)
            if j is None:
                raise KeyError(job_id)
            return j

    def start_job(self, req: dict[str, Any]) -> Job:
        job_id = uuid.uuid4().hex[:12]
        now = time.time()

        job_base = self.serve_output_dir / "_jobs"
        job_dir = job_base / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        args = dict(self.defaults)
        args.update({k: v for k, v in (req or {}).items() if v is not None})

        publish = bool(args.pop("publish", True))

        job = Job(
            id=job_id,
            created_at=now,
            status="running",
            args=args,
            job_dir=job_dir,
            publish=publish,
        )

        with self.lock:
            self.jobs[job_id] = job

        t = threading.Thread(target=self._run_subprocess, args=(job_id,), daemon=True)
        t.start()
        return job

    def cancel_job(self, job_id: str) -> None:
        j = self.get_job(job_id)
        if j.pid is None:
            return
        try:
            os.kill(j.pid, 15)
        except Exception:
            pass

    def _append_log(self, job: Job, line: str) -> None:
        s = line.rstrip("\n")
        if not s:
            return
        with self.lock:
            job.logs.append(s)

    def _publish_outputs(self, job: Job) -> None:
        src = job.job_dir
        dst = self.serve_output_dir

        files = [
            "domain_calibration.csv",
            "author_source_calibration.csv",
            "weekly_news_source_trends.csv",
            "weekly_affective_polarization.csv",
            "author_profiles_nextlevel_bias_polarization.csv",
            "author_profiles_scored.csv",
            "dashboard_grid.html",
        ]
        dirs = ["authors", "web_cache"]

        with self.publish_lock:
            for rel in files:
                sp = src / rel
                if not sp.exists():
                    continue
                dp = dst / rel
                dp.parent.mkdir(parents=True, exist_ok=True)
                tmp = dp.with_suffix(dp.suffix + ".tmp")
                shutil.copy2(sp, tmp)
                tmp.replace(dp)

            for rel in dirs:
                sp = src / rel
                if not sp.exists() or not sp.is_dir():
                    continue
                dp = dst / rel
                dp.mkdir(parents=True, exist_ok=True)
                shutil.copytree(sp, dp, dirs_exist_ok=True)

    def _run_subprocess(self, job_id: str) -> None:
        try:
            job = self.get_job(job_id)
        except KeyError:
            return

        input_dir = _resolve_under_root(job.args.get("input_dir"), ROOT / "data" / "raw")
        mbfc = _resolve_under_root(job.args.get("mbfc"), ROOT / "data" / "mbfc" / "mbfc_bias_factual.csv")
        template = _resolve_under_root(job.args.get("template"), ROOT / "templates" / "dashboard_grid")
        seed_labels = job.args.get("seed_labels")
        fetch_web = bool(job.args.get("fetch_web", False))

        dashboard_out = job.job_dir / "dashboard_grid.html"

        cmd = [
            "python",
            str((ROOT / "scripts" / "run_pipeline.py").resolve()),
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(job.job_dir),
            "--mbfc",
            str(mbfc),
            "--template",
            str(template),
            "--dashboard-out",
            str(dashboard_out),
        ]
        if seed_labels:
            cmd += ["--seed-labels", str(_resolve_under_root(seed_labels, ROOT / "seed_labels.csv"))]
        if fetch_web:
            cmd += ["--fetch-web"]

        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"

        self._append_log(job, "$ " + " ".join(cmd))

        p = None
        try:
            p = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )
            with self.lock:
                job.pid = int(p.pid)

            assert p.stdout is not None
            for line in p.stdout:
                self._append_log(job, line)

            code = p.wait()
            with self.lock:
                job.exit_code = int(code)
                job.ended_at = time.time()
                job.status = "success" if code == 0 else "error"

            if code == 0 and job.publish:
                try:
                    self._append_log(job, "Publishing outputs...")
                    self._publish_outputs(job)
                    self._append_log(job, "Published.")
                except Exception as e:
                    self._append_log(job, "Publish failed: " + str(e))
        except Exception as e:
            with self.lock:
                job.status = "error"
                job.exit_code = -1
                job.ended_at = time.time()
            self._append_log(job, "Runner error: " + str(e))
        finally:
            if p is not None:
                try:
                    p.stdout and p.stdout.close()
                except Exception:
                    pass


def build_app(serve_output_dir: Path, defaults: dict[str, Any]) -> FastAPI:
    app = FastAPI()
    runner = JobRunner(serve_output_dir=serve_output_dir, defaults=defaults)

    def _load_csv(rel: str) -> list[dict[str, Any]]:
        p = serve_output_dir / rel
        if not p.exists():
            return []
        try:
            import pandas as pd
            import numpy as np
        except Exception:
            return []
        try:
            df = pd.read_csv(p)
        except Exception:
            return []
        return df.replace({np.nan: None}).to_dict(orient="records")

    def _summary_from_outputs() -> dict[str, Any]:
        try:
            import pandas as pd
        except Exception:
            pd = None

        authors_path = serve_output_dir / "author_profiles_scored.csv"
        domains_path = serve_output_dir / "domain_calibration.csv"

        authors = None
        domains = None
        if pd is not None and authors_path.exists():
            try:
                authors = pd.read_csv(authors_path)
            except Exception:
                authors = None
        if pd is not None and domains_path.exists():
            try:
                domains = pd.read_csv(domains_path)
            except Exception:
                domains = None

        date_start = "—"
        date_end = "—"
        if pd is not None:
            try:
                input_dir = _resolve_under_root(defaults.get("input_dir"), ROOT / "data" / "raw")
                mp = input_dir / "messages.csv"
                if mp.exists():
                    m = pd.read_csv(mp, usecols=["timestamp_iso"])
                    ts = pd.to_datetime(m["timestamp_iso"], errors="coerce").dropna()
                    if not ts.empty:
                        date_start = ts.min().strftime("%Y-%m-%d")
                        date_end = ts.max().strftime("%Y-%m-%d")
            except Exception:
                pass

        authors_n = int(authors["author"].nunique()) if authors is not None and "author" in authors.columns else 0
        msg_total = 0
        if authors is not None:
            try:
                msg_total = int(pd.to_numeric(authors.get("messages", 0), errors="coerce").fillna(0).sum())
            except Exception:
                msg_total = 0

        unique_domains = int(domains["domain"].nunique()) if domains is not None and "domain" in domains.columns else 0
        calibrated_domains = 0
        if domains is not None:
            try:
                if "calibration_method" in domains.columns:
                    calibrated_domains = int(domains["calibration_method"].isin(["mbfc", "inferred"]).sum())
                elif "is_calibrated" in domains.columns:
                    calibrated_domains = int(domains["is_calibrated"].fillna(False).astype(bool).sum())
            except Exception:
                calibrated_domains = 0

        return {
            "authors": authors_n,
            "messages": msg_total,
            "date_start": date_start,
            "date_end": date_end,
            "unique_domains": unique_domains,
            "calibrated_domains": calibrated_domains,
        }

    @app.get("/api/config")
    def config() -> dict[str, Any]:
        return {
            "serve_output_dir": str(serve_output_dir),
            "defaults": dict(defaults),
        }

    @app.get("/api/jobs")
    def jobs() -> list[dict[str, Any]]:
        return runner.list_jobs()

    @app.get("/api/data")
    def data() -> dict[str, Any]:
        return {
            "summary": _summary_from_outputs(),
            "authors": _load_csv("author_profiles_scored.csv"),
            "domains": _load_csv("domain_calibration.csv"),
            "weekly_news": _load_csv("weekly_news_source_trends.csv"),
            "weekly_aff": _load_csv("weekly_affective_polarization.csv"),
        }

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str) -> dict[str, Any]:
        try:
            j = runner.get_job(job_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="job not found")
        with runner.lock:
            return {
                "id": j.id,
                "created_at": j.created_at,
                "ended_at": j.ended_at,
                "status": j.status,
                "pid": j.pid,
                "exit_code": j.exit_code,
                "publish": bool(j.publish),
                "job_dir": str(j.job_dir),
                "args": dict(j.args),
                "logs": list(j.logs)[-400:],
            }

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str) -> dict[str, Any]:
        runner.cancel_job(job_id)
        return {"ok": True}

    @app.post("/api/train")
    async def train(request: Request) -> dict[str, Any]:
        try:
            payload = await request.json()
            if payload is None:
                payload = {}
        except Exception:
            payload = {}
        try:
            j = runner.start_job(payload)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        return {"job_id": j.id}

    @app.get("/", response_model=None)
    def root():
        p = serve_output_dir / "dashboard_grid.html"
        if not p.exists():
            return HTMLResponse(
                "<html><body><pre>dashboard_grid.html not found. Run a train job or generate outputs first.</pre></body></html>",
                status_code=200,
            )
        return FileResponse(p)

    app.mount("/", StaticFiles(directory=str(serve_output_dir), html=False), name="static")

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--input-dir", default="data/raw")
    ap.add_argument("--output-dir", default="outputs")
    ap.add_argument("--mbfc", default="data/mbfc/mbfc_bias_factual.csv")
    ap.add_argument("--template", default="templates/dashboard_grid")
    ap.add_argument("--seed-labels", default=None)
    ap.add_argument("--fetch-web", action="store_true")
    args = ap.parse_args()

    serve_output_dir = _resolve_under_root(args.output_dir, ROOT / "outputs")
    serve_output_dir.mkdir(parents=True, exist_ok=True)

    defaults = {
        "input_dir": args.input_dir,
        "mbfc": args.mbfc,
        "template": args.template,
        "seed_labels": args.seed_labels,
        "fetch_web": bool(args.fetch_web),
        "publish": True,
    }

    app = build_app(serve_output_dir=serve_output_dir, defaults=defaults)

    import uvicorn

    uvicorn.run(app, host=args.host, port=int(args.port), log_level="info")


if __name__ == "__main__":
    main()
