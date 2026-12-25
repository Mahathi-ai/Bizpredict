# BizPredict AI - Small Business Revenue Forecasting

A Streamlit application for small businesses. It supports CSV/Excel uploads, monthly revenue analysis, ARIMA forecasts, optional expense/profit analysis, automatic data-based insights, a rule-based business Q&A assistant, and PDF/Excel reports.

## 1. Requirements
- Windows 10/11
- Python 3.10, 3.11, or 3.12
- Visual Studio Code

## 2. Run locally in VS Code (Windows PowerShell)

1. Extract this ZIP file.
2. Open the extracted `bizpredict_ai` folder in VS Code.
3. Open **Terminal > New Terminal**.
4. Create a virtual environment:

   ```powershell
   py -m venv .venv
   ```

5. Activate it:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, run this once in that terminal, then activate again:

   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .\.venv\Scripts\Activate.ps1
   ```

6. Install packages:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

7. Start the app:

   ```powershell
   python -m streamlit run app.py
   ```

8. Your browser should open at `http://localhost:8501`. If it does not, copy that address into Chrome.

To stop the app, click the terminal and press `Ctrl + C`.

## 3. Prepare your data

Upload a CSV or Excel file with:
- A date column
- A revenue or sales column
- An optional expense/cost column

Example:

| Date | Revenue | Expenses |
|---|---:|---:|
| 2025-01-01 | 45000 | 28000 |
| 2025-02-01 | 52000 | 31000 |
| 2025-03-01 | 49000 | 29500 |

Use at least 12 months of historical data for ARIMA forecasting. The values above are examples only. Select the correct columns in the app after uploading.

## 4. Deploy free using Streamlit Community Cloud

1. Create/sign in to a GitHub account.
2. Create a **public** repository, for example `bizpredict-ai`.
3. Upload `app.py` and `requirements.txt` from this folder to the repository root.
4. Open https://share.streamlit.io/ and sign in with GitHub.
5. Choose **Create app**.
6. Select your repository, branch (`main`) and main file path (`app.py`).
7. Select **Deploy** and wait for the build to finish.
8. Streamlit will provide a public app URL you can share.

If deployment fails, open the app's **Manage app > Logs** page and check the first error. Make sure `app.py` and `requirements.txt` are both in the repository root.

## Important notes
- The chatbot in this version is a local, rule-based Q&A assistant. It answers a set of common questions using the uploaded data; it is not a generative AI model and needs no paid API key.
- Automatic insights are rule-based analytical observations, not professional financial advice.
- ARIMA forecasts are estimates and can be unreliable when data is short, irregular, or highly seasonal.
- This version does not include user accounts or a database. Do not upload confidential customer details or sensitive business records to a public demo.
- For a real business deployment, add authentication, secure storage, privacy controls, data validation and backup before collecting customer/business data.
