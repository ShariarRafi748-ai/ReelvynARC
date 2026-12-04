@echo off
set "REELVYN_HOME=D:\ReelvynARC"
set "TEMP=D:\ReelvynARC\temp"
set "TMP=D:\ReelvynARC\temp"
set "HF_HOME=D:\ReelvynARC\models"
set "HF_HUB_DISABLE_XET=1"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"
set "XDG_CACHE_HOME=D:\ReelvynARC\cache"
set "PATH=%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg.Essentials_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.0.2-essentials_build\bin;%LOCALAPPDATA%\Microsoft\WinGet\Links;%PATH%"
cd /d "D:\ReelvynARC"
"D:\ReelvynARC\.venv\Scripts\python.exe" "D:\ReelvynARC\reelvyn_arc.py" %*
