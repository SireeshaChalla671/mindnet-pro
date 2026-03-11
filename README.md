# MindNet Pro — Student Mental Health ANN

Real ANN ensemble for student mental health prediction.

## Quick Start (Local)
```bash
pip install flask numpy gunicorn
python app.py
# → http://localhost:5000
```

## Deploy to Render (Free)
1. Push this repo to GitHub
2. Go to render.com → New Web Service
3. Connect your GitHub repo
4. Build Command: `pip install -r requirements.txt`
5. Start Command: `gunicorn app:app`
6. Done ✅

## Deploy to Railway
```bash
npm install -g @railway/cli
railway login
railway init
railway up
```

## Model
- Architecture: [17→128→256→128→64→3] × 3 ensemble
- Accuracy: 87.94%  F1: 0.878  AUC: 0.974
- Features: 11 raw + 6 engineered interaction terms
- All weights stored in JSON (no scikit-learn dependency)
