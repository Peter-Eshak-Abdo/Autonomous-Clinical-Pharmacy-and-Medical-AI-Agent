## تشغيل أول مرة

```powershell
cd medguard-clinical-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
python scripts/seed_real_medical_data.py
cd frontend
npm install
npm run build
cd ..
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

أو بأمر واحد:

```powershell
powershell -ExecutionPolicy Bypass -File .\medguard-clinical-agent\start.ps1
```

## التشغيل العادي بعد كده

```powershell
cd medguard-clinical-agent
.\.venv\Scripts\Activate.ps1
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
