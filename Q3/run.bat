@echo off
chcp 65001 >nul
echo ========================================
echo DWTS Full Analysis - Windows Run Script
echo ========================================
echo.

REM Check venv
if exist ".venv\Scripts\activate.bat" (
    echo Activating venv...
    call .venv\Scripts\activate.bat
) else (
    echo Venv not found, using system Python
    echo Suggested: python -m venv .venv
    echo Then: .venv\Scripts\activate
    echo Then: pip install -r requirements.txt
    echo.
)

echo Running full analysis (modeling + judge vs fan + region impact)...
python run_all.py

echo.
echo Done! Outputs in outputs folder
pause
