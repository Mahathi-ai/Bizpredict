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
| `MAIL_TOKEN` | Shared secret for tha<img width="1801" height="1012" alt="login png" src="https://github.com/user-attachments/assets/e307397a-8653-4f0b-9002-d1b66356e04b" />
<img width="1801" height="1012" alt="login png" src="https://github.com/user-attachments/assets/f0a95c21-a5e4-4ccc-bd44-7a4bb3e36a8b" />
<img width="1801" height="1012" alt="Screenshot 2026-12-26 154025" src="https://github.com/user-attachments/assets/6aa4d255-368b-4414-a880-0fbb1d4b04e3" />
<img width="1801" height="1012" alt="Screenshot 2026-12-26 154025" src="https://github.com/user-attachments/assets/77372b79-fea7-46b2-a5e4-6c6a9ea784b0" />
<img width="1801" height="1012" alt="Screenshot 2026-12-26 154025" src="https://github.com/user-attachments/assets/ec62d829-31fb-48ee-9ced-3ed32f63f1fa" />
t script |
| `.streamlit/secrets.toml` | Google sign-in settings (`[auth]`) |

Never commit real keys, secrets or database files.
