# BizPredict

Revenue forecasting for small businesses.

**Live demo:** https://bizpredict.onrender.com
(Free hosting: the first load may take about a minute.)

## Features

- Upload business data and view revenue performance
- Forecast future revenue with ARIMA
- Chat and voice assistant
- Email sign up and login, plus Google sign-in
- Password reset with an emailed 6-digit code
- Passwords stored as salted PBKDF2 hashes

## Built with

Python, Streamlit, Pandas, NumPy, Plotly, statsmodels, PostgreSQL (Neon), Google OAuth, Google Apps Script and Render.

## Run locally

```bash
git clone https://github.com/Mahathi-ai/Bizpredict.git
cd Bizpredict
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Without extra settings, the app uses a local SQLite database, and Google sign-in and password reset are unavailable.

## Configuration

| Setting | Purpose |
|---|---|
| `DATABASE_URL` | PostgreSQL connection string |
| `MAIL_URL` | Apps Script web app URL for reset emails |
| `MAIL_TOKEN` | Shared secret for that script |
| `.streamlit/secrets.toml` | Google sign-in settings (`[auth]`) |

Never commit real keys, secrets or database files.
