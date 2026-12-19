@echo off
setlocal
cd /d "%~dp0"
if not exist .venv (
  py -3.10 -m venv .venv
  if errorlevel 1 py -3 -m venv .venv
)
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cd backend
python app.py
