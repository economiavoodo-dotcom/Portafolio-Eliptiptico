@echo off
cd /d %~dp0
if not exist .venv (py -3.11 -m venv .venv)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -e ".[all]"
if not exist config\settings.yaml copy config\settings.example.yaml config\settings.yaml
echo Instalacion terminada. Edita config\settings.yaml y abre MT5 antes de descargar.
pause
