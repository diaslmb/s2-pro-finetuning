@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
python search_kazakh_tts.py > out_utf8.txt 2>&1
echo Done > done.txt
