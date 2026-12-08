@echo off
cd /d "%~dp0"
py -3.11 -m venv .venv
if errorlevel 1 goto fail
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements-models.txt
if errorlevel 1 goto fail
echo Setup finished. Run start_windows.bat
pause
exit /b 0
:fail
echo Setup failed. Install Python 3.11 and check your internet connection.
pause
exit /b 1
