@echo off
cd /d "%~dp0"

echo Starting XAUUSD VSA Live Server + Serveo Tunnel...

start "VSA-MT5-Server" /min cmd /c "for /L %%i in (1,0,2) do (C:\Users\samim\AppData\Local\Python\pythoncore-3.14-64\python.exe -u server.py & timeout /t 3 /nobreak >nul)"
start "VSA-Serveo-Tunnel" /min cmd /c "for /L %%i in (1,0,2) do (ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=15 -o ExitOnForwardFailure=yes -R 80:127.0.0.1:8000 serveo.net > tunnel.log 2>&1 & timeout /t 5 /nobreak >nul)"

echo Both processes started minimized. Check tunnel.log for your public Serveo URL.
