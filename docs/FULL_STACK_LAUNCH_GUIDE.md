# MasriNLP — Full-Stack Launch & Operations Guide

**Local URLs:**
- **Frontend Web App:** `http://localhost:5173`
- **Backend REST API:** `http://127.0.0.1:8000`
- **Interactive Swagger UI:** `http://127.0.0.1:8000/docs`

---

## 1. Environment & Storage Constraints

All tooling, caches, Python virtual environments (`.venv`), `node_modules`, Vite builds (`frontend/dist/`), and operational logs (`logs/`) reside on drive **`F:\`** (`F:\MNU\Lvl 400\NLP\MasriNLP`) to protect drive **`C:\`** (only ~`2.31 GB` free).

Both PowerShell startup scripts automatically configure:
- `npm_config_cache = F:\MNU\Lvl 400\NLP\MasriNLP\.cache\npm`
- `HF_HOME / TORCH_HOME / PIP_CACHE_DIR` on `F:\`
- `TEMP / TMP = F:\MNU\Lvl 400\NLP\MasriNLP\.tmp`

---

## 2. One-Command Full-Stack Launch & Shutdown (Windows PowerShell)

### Start Everything (Recommended)
```powershell
cd "F:\MNU\Lvl 400\NLP\MasriNLP"
.\scripts\start_masrinlp.ps1
```
This script:
1. Launches single-worker FastAPI Uvicorn (`--workers 1 --host 127.0.0.1 --port 8000`) via `scripts\start_backend.ps1`.
2. Verifies `GET /api/v1/health` and `GET /api/v1/ready` via `scripts\check_backend.ps1`.
3. Launches the Vite frontend dev server (`--host localhost --port 5173 --strictPort`) via `scripts\start_frontend.ps1`.

### Check Server Health Individually
```powershell
.\scripts\check_backend.ps1
.\scripts\check_frontend.ps1
```

### Stop Everything Cleanly
```powershell
.\scripts\stop_masrinlp.ps1
```
This stops only the PIDs recorded in `logs/backend_server.pid.json` and `logs/frontend_server.pid.json`. Unrelated processes are never terminated.

---

## 3. Manual Development & Verification Commands

### Frontend Checks (TypeScript, ESLint, Vitest, Build)
```powershell
$env:npm_config_cache = "F:\MNU\Lvl 400\NLP\MasriNLP\.cache\npm"
$env:TEMP = "F:\MNU\Lvl 400\NLP\MasriNLP\.cache\tmp"
$env:TMP  = "F:\MNU\Lvl 400\NLP\MasriNLP\.cache\tmp"
Set-Location "F:\MNU\Lvl 400\NLP\MasriNLP\frontend"
npm run typecheck
npm run lint
npm test
npm run build
```

### Live Full-Stack HTTP E2E Suite (with both servers running)
```powershell
. .\scripts\activate_env.ps1
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe .\scripts\verify_fullstack_e2e.py
```

### Full Python Unit & Integration Suite (stop live servers first to keep full 6 GiB GPU headroom)
```powershell
.\scripts\stop_masrinlp.ps1
. .\scripts\activate_env.ps1
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m pytest -v .\tests
```

---

## 4. Operational Notes

- **Single GPU Worker Rule:** Keep Uvicorn at `--workers 1` on the local 6 GiB RTX 3060 Laptop GPU; spawning multiple workers duplicates ~2.2 GiB VRAM + ~6.7 GiB RAM per worker.
- **CORS Alignment:** Backend `backend/app/config.py` explicitly allows `http://localhost:5173` and `http://127.0.0.1:5173` without wildcard `*` credentials. Always access the frontend on port `5173` matching those origins (or update `MASRINLP_CORS_ORIGINS` / `frontend/.env` from `frontend/.env.example` if overriding ports).
- **Space-Safe Launch on Windows:** Notice `scripts/start_frontend.ps1` invokes `node` with relative argument `node_modules\vite\bin\vite.js` inside `WorkingDirectory` (`frontend\`) so the space in `Lvl 400` never splits command-line tokens.
