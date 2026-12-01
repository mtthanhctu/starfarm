@echo off
REM Starfarm demo for Windows: double-click. No Docker, no database setup.
cd /d "%~dp0"
where uv >nul 2>nul
if errorlevel 1 (
  if exist "%USERPROFILE%\.local\bin\uv.exe" (
    set "PATH=%USERPROFILE%\.local\bin;%PATH%"
  ) else (
    echo uv is not installed. Installing it from https://astral.sh/uv ...
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    set "PATH=%USERPROFILE%\.local\bin;%PATH%"
  )
)
echo Installing Starfarm (first run takes a few minutes)...
uv sync --extra llm --extra translate --extra research || goto :error
uv run starfarm demo
goto :eof
:error
echo.
echo Installation failed. See the messages above, or README.md.
pause
