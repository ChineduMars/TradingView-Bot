@echo off
title Trading Bot
color 0A
echo.
echo ============================================================
echo   TRADING BOT - MT5 / Exness
echo ============================================================
echo.
echo  Checking MT5 is running...
echo  Make sure AutoTrading is ENABLED in MT5 toolbar.
echo.
echo  Press any key to start the bot...
echo  Press CTRL+C at any time to stop.
echo.
pause >nul

:start
echo.
echo [%date% %time%] Starting bot...
echo.

.venv\Scripts\python.exe execution/bot/main.py

echo.
echo [%date% %time%] Bot stopped or crashed.
echo.
echo  Restart in 10 seconds... (Press CTRL+C to cancel)
timeout /t 10

goto start
