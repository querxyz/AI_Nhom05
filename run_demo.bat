@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || (echo [LOI] Khong mo duoc thu muc demo. & pause & exit /b 1)
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONHOME="
set "PYTHONPATH="
set "GRADIO_ANALYTICS_ENABLED=False"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "VENV=.venv-demo"
set "PY=%VENV%\Scripts\python.exe"
set "ERRORLEVEL="
set "CHECK=import struct,sys,sysconfig,venv; ok=sys.implementation.name=='cpython' and sys.version_info.major==3 and sys.version_info.minor in (11,12,13,14) and struct.calcsize('P')==8 and not sysconfig.get_config_var('Py_GIL_DISABLED'); print(1 if ok else 0)"
chcp 65001 >nul

echo [1/4] Kiem tra tep va Python ...
if not exist "app.py" goto missing
if not exist "requirements-demo.txt" goto missing
if not defined MODEL_PATH if not exist "best.pt" goto missing
if not exist "%PY%" goto create
call :verify_env
if "%ERRORLEVEL%"=="0" goto deps
echo Moi truong cu khong hoat dong. Dang tim Python de sua lai ...

:create
echo [2/4] Tim Python x64 tu 3.11 den 3.14 ...
set "BASE="
call :probe py -3.12
call :probe py -3.13
call :probe py -3.11
call :probe py -3.14
call :probe python
if not defined BASE goto nopy
echo Da chon %BASE%
%BASE% -c "import sys; print(sys.executable, sys.version.split()[0])"
if not "%ERRORLEVEL%"=="0" goto nopy
echo Dang tao moi truong %VENV% ...
%BASE% -m venv "%VENV%"
if not "%ERRORLEVEL%"=="0" goto broken
call :verify_env
if not "%ERRORLEVEL%"=="0" goto broken
goto install

:probe
if defined BASE exit /b 0
%* -c "%CHECK%" 2>nul | findstr /x "1" >nul
if not "%ERRORLEVEL%"=="0" exit /b 1
set "BASE=%*"
exit /b 0

:verify_env
if not exist "%PY%" exit /b 1
"%PY%" -c "%CHECK%" 2>nul | findstr /x "1" >nul
if not "%ERRORLEVEL%"=="0" exit /b 1
"%PY%" -c "import pip,sys; sys.exit(int(sys.prefix==sys.base_prefix))" >nul 2>&1
if not "%ERRORLEVEL%"=="0" exit /b 1
exit /b 0

:deps
echo [2/4] Kiem tra moi truong da co ...
if not exist "%VENV%\demo-installed.txt" goto install
fc /b "requirements-demo.txt" "%VENV%\demo-installed.txt" >nul
if not "%ERRORLEVEL%"=="0" goto install
"%PY%" -m pip check
if not "%ERRORLEVEL%"=="0" goto install
"%PY%" -c "import torch, torchvision, cv2, gradio, ultralytics, PIL"
if not "%ERRORLEVEL%"=="0" goto install
echo [3/4] Thu vien da san sang.
goto launch

:install
if not exist "%PY%" goto broken
echo [3/4] Cai thu vien CPU. Lan dau can Internet va co the mat vai phut ...
"%PY%" -m pip install --upgrade pip
if not "%ERRORLEVEL%"=="0" goto fail
"%PY%" -m pip install --timeout 120 "torch==2.10.0+cpu" "torchvision==0.25.0+cpu" --extra-index-url https://download.pytorch.org/whl/cpu
if not "%ERRORLEVEL%"=="0" goto fail
"%PY%" -m pip install --timeout 120 -r "requirements-demo.txt"
if not "%ERRORLEVEL%"=="0" goto fail
"%PY%" -m pip check
if not "%ERRORLEVEL%"=="0" goto fail
copy /y "requirements-demo.txt" "%VENV%\demo-installed.txt" >nul
if not "%ERRORLEVEL%"=="0" goto fail

:launch
echo [4/4] Dang chay YOLO11. Giu cua so nay mo, nhan Ctrl+C de dung.
"%PY%" -u "app.py" %*
if not "%ERRORLEVEL%"=="0" goto fail
popd
exit /b 0

:missing
echo [LOI] Hay giai nen day du app.py, best.pt, requirements-demo.txt va run_demo.bat vao cung thu muc.
goto stop
:nopy
echo [LOI] Khong tim thay CPython 3.11 - 3.14 x64 phu hop.
echo Neu dang dung Python Install Manager, mo CMD va chay:
echo   py install 3.12
echo   py -3.12 --version
echo Hoac cai Python x64 tu https://www.python.org/downloads/windows/
echo Chon Add Python to PATH. Sau do chay lai run_demo.bat.
goto stop
:broken
echo [LOI] Khong tao duoc %PY% hoac pip chua hoat dong.
echo Hay giai nen vao thu muc co quyen ghi va doi ten .venv-demo neu co.
goto stop
:fail
echo [LOI] Xem loi chi tiet phia tren.
:stop
popd
pause
exit /b 1
