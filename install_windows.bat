@echo off
cd /d "%~dp0"
py -3.11 --version >nul 2>&1
if not errorlevel 1 goto use_python311
py -3.10 --version >nul 2>&1
if errorlevel 1 goto no_supported_python
echo Using Python 3.10.
py -3.10 -m venv .venv
if errorlevel 1 goto venv_failed
goto venv_ready

:use_python311
echo Using Python 3.11.
py -3.11 -m venv .venv
if errorlevel 1 goto venv_failed
goto venv_ready

:no_supported_python
echo Install 64-bit Python 3.11 (preferred) or Python 3.10, then retry.
pause
exit /b 1

:venv_failed
echo Could not create the virtual environment.
pause
exit /b 1

:venv_ready
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
if errorlevel 1 (echo Installation failed. Read the error above. & pause & exit /b 1)
if not exist .env copy .env.example .env
if not exist data mkdir data
if not exist models mkdir models
echo Installation complete. See README.md for the offline Vosk model setup.
pause
