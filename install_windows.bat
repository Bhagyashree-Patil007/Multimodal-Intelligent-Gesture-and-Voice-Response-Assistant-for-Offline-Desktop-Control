@echo off
setlocal
cd /d "%~dp0"

echo ================================================================
echo Multimodal Intelligent Gesture and Voice Assistant - Setup
echo ================================================================

REM Reuse an existing virtual environment without deleting or overwriting it.
if exist ".venv\Scripts\python.exe" (
    echo Existing .venv detected. Reusing it without modifying project data.
    ".venv\Scripts\python.exe" -c "import sys; raise SystemExit(0 if sys.version_info[:2] in ((3,10),(3,11)) else 1)" >nul 2>&1
    if errorlevel 1 (
        echo ERROR: Existing .venv does not use Python 3.10 or 3.11.
        echo Keep your data safe, create a backup if needed, and manually recreate .venv with 64-bit Python 3.11 or 3.10.
        pause
        exit /b 1
    )
    goto venv_ready
)

REM Find a supported 64-bit Python installation (3.11 preferred, then 3.10).
set "PY_CMD="
py -3.11 -c "import struct; raise SystemExit(0 if struct.calcsize('P')*8==64 else 1)" >nul 2>&1
if not errorlevel 1 (
    set "PY_CMD=py -3.11"
    echo Using 64-bit Python 3.11.
    goto create_venv
)

py -3.10 -c "import struct; raise SystemExit(0 if struct.calcsize('P')*8==64 else 1)" >nul 2>&1
if not errorlevel 1 (
    set "PY_CMD=py -3.10"
    echo Using 64-bit Python 3.10.
    goto create_venv
)

python -c "import sys, struct; raise SystemExit(0 if sys.version_info[:2] in ((3,10),(3,11)) and struct.calcsize('P')*8==64 else 1)" >nul 2>&1
if not errorlevel 1 (
    set "PY_CMD=python"
    echo Using 64-bit Python found on PATH.
    goto create_venv
)

echo ERROR: No supported 64-bit Python 3.11 (preferred) or Python 3.10 installation was found.
echo Install 64-bit Python 3.11 from python.org, then run this script again.
pause
exit /b 1

:create_venv
echo Creating virtual environment in .venv ...
%PY_CMD% -m venv .venv
if errorlevel 1 (
    echo ERROR: Could not create the virtual environment in .venv.
    pause
    exit /b 1
)

:venv_ready
call ".venv\Scripts\activate.bat"
if errorlevel 1 (
    echo ERROR: Failed to activate .venv.
    pause
    exit /b 1
)

REM Warn if conflicting OpenCV packages are already present (do not silently remove user packages).
python -m pip show opencv-python >nul 2>&1
if not errorlevel 1 (
    echo WARNING: Duplicate OpenCV package 'opencv-python' detected alongside requirements.txt's 'opencv-contrib-python'.
    echo Consider running: python -m pip uninstall opencv-python opencv-contrib-python
    echo and then:         python -m pip install opencv-contrib-python==4.11.0.86
)

echo Upgrading packaging tools inside .venv ...
python -m pip install --upgrade pip setuptools wheel
if errorlevel 1 (
    echo ERROR: Failed to upgrade pip, setuptools, or wheel.
    pause
    exit /b 1
)

echo Installing core dependencies from requirements.txt ...
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Dependency installation failed. Review the error above.
    pause
    exit /b 1
)

if not exist ".env" (
    if exist ".env.example" (
        copy ".env.example" ".env" >nul
        echo Created .env from .env.example.
    )
) else (
    echo Existing .env preserved.
)

if not exist "data" mkdir "data"
if not exist "models" mkdir "models"

echo.
echo Setup complete.
echo Note: Existing .env, data\assistant.db, datasets, and models were preserved.
echo Optional ML evaluation dependencies: python -m pip install -r requirements-ml.txt
echo See README.md for offline Vosk English model setup.
pause
endlocal
