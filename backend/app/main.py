import json
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.config import DEFAULT_PARAMS, RESULTS_DIR, SteadyActiveParams
from app.engines.backtest_engine import run_v1_backtest

app = FastAPI(title="台股穩健積極型資金操作系統 V1.0", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

CURRENT_PARAMS = DEFAULT_PARAMS
FRONTEND_DIR = Path(__file__).resolve().parent.parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def index():
    html = FRONTEND_DIR / "dashboard.html"
    if html.exists():
        return FileResponse(html)
    return HTMLResponse("<h1>Not ready</h1>")


@app.get("/api/health")
def health():
    return {"status": "ok", "version": "1.0.0"}


@app.get("/api/params")
def get_params():
    return CURRENT_PARAMS.model_dump()


@app.post("/api/run")
def run_backtest(params: Optional[SteadyActiveParams] = None):
    global CURRENT_PARAMS
    if params is not None:
        CURRENT_PARAMS = params
    return run_v1_backtest(CURRENT_PARAMS)


@app.get("/api/results")
def get_results():
    f = RESULTS_DIR / "v1_results.json"
    if not f.exists():
        raise HTTPException(status_code=404, detail="尚未執行回測")
    return json.loads(f.read_text(encoding="utf-8"))
