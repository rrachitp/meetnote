@echo off
REM Build a standalone Windows app into dist\MeetNote\MeetNote.exe
cd /d "%~dp0"
call .venv\Scripts\activate.bat || (echo Run setup.bat first & exit /b 1)
pip install pyinstaller
pyinstaller --noconfirm --clean --windowed --name MeetNote ^
  --icon assets\icon.ico ^
  --paths src ^
  --collect-submodules meetnote ^
  --collect-data meetnote ^
  --collect-all faster_whisper ^
  --collect-all ctranslate2 ^
  --collect-all soundcard ^
  --add-data "samples;samples" ^
  --add-data "eval;eval" ^
  launcher.py || exit /b 1
echo.
echo Built: dist\MeetNote\MeetNote.exe
pause
