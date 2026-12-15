@echo off
setlocal
cd /d "%~dp0"

echo ======================================================
echo   LUXE HOTEL - RESERVATION INTELLIGENCE DASHBOARD
echo ======================================================

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating Python virtual environment...
    where py >nul 2>nul
    if %errorlevel%==0 (
        py -3 -m venv .venv
    ) else (
        python -m venv .venv
    )
    if errorlevel 1 goto error
)

call ".venv\Scripts\activate.bat"
if errorlevel 1 goto error

echo [2/3] Installing or checking dependencies...
python -m pip install --upgrade pip
if errorlevel 1 goto error
python -m pip install -r requirements.txt
if errorlevel 1 goto error

echo [3/3] Starting dashboard...
python -m streamlit run app.py
if errorlevel 1 goto error

goto end

:error
echo.
echo There was a problem starting the dashboard.
echo Check Python installation and the messages above.
pause

:end
endlocal
