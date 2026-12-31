@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
  python -m venv .venv
  if errorlevel 1 goto fail
)
"%PY%" -c "import streamlit, sklearn, matplotlib, pandas, scipy, numpy" >nul 2>&1
if errorlevel 1 (
  "%PY%" -m pip install -r requirements.txt
  if errorlevel 1 goto fail
)
if exist "models\rank\model_quantized.onnx" (
  "%PY%" -c "import onnxruntime, tokenizers" >nul 2>&1
  if errorlevel 1 (
    "%PY%" -m pip install -r requirements-neural.txt
    if errorlevel 1 goto fail
  )
)
"%PY%" -m streamlit run app.py
if not errorlevel 1 exit /b 0
:fail
echo Check your Python installation, dependencies and port 8517.
pause
exit /b 1
