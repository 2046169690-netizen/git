@echo off
cd /d "%~dp0"
set "SUMO_HOME=H:\SUMO"
set "PATH=H:\SUMO\bin;%PATH%"
call ".venv-sb3\Scripts\activate.bat"
echo SB3 environment is ready.
echo Python: %CD%\.venv-sb3\Scripts\python.exe
echo SUMO_HOME: %SUMO_HOME%
echo.
echo Try:
echo   python test_sb3_import.py
cmd /k
