@echo off
rem Double-click this to ask your Ollama models the questions.
rem You can close the window any time. Run it again and it picks up where it left off.
cd /d "%~dp0"
set PY=python
where py >nul 2>nul && set PY=py
%PY% llm\generate.py %*
pause
