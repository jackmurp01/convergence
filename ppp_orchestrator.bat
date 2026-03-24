@echo off
cd /d "%~dp0"
"C:\Users\jackmurp\AppData\Local\Programs\Python\Python313\python.exe" "%~dp0orchestrator_main.py" --config "%~dp0config.yaml"
pause
