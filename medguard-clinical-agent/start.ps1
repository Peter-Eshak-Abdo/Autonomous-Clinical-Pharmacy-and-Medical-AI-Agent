# MedGuard single-command startup (Windows PowerShell):  powershell -ExecutionPolicy Bypass -File .\start.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path .venv)) { py -3 -m venv .venv }
& .\.venv\Scripts\python.exe -m pip install -q -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
if (-not (Test-Path data\clinic.db) -or -not (Test-Path data\chroma_db)) { & .\.venv\Scripts\python.exe scripts\seed_real_medical_data.py }
if (-not (Test-Path frontend\dist\index.html)) { Push-Location frontend; npm install; npm run build; Pop-Location }
Write-Host "MedGuard -> http://localhost:8000"
& .\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
