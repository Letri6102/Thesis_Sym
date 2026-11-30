@echo off
setlocal
rem Xem tien do V2: %% hoan thanh va gio xong du kien, lam moi moi 60 giay. Chi doc, dong luc nao cung duoc.
for %%I in ("%~dp0..\..") do set "REPO=%%~fI"
for %%I in ("%REPO%\..") do set "ROOT=%%~fI"
set "TEMP=%ROOT%\tmp"
set "TMP=%ROOT%\tmp"
set "PYTHONUTF8=1"
set "DATA=%ROOT%\DISFA"
set "VPY=%REPO%\.venv-pc\Scripts\python.exe"
if not exist "%ROOT%\tmp" mkdir "%ROOT%\tmp"
if not exist "%VPY%" (echo [LOI] Chua cai dat moi truong: chay train_data_co_san.bat truoc & goto :fail)
cd /d "%REPO%"
"%VPY%" pc\train_v2_run.py progress --watch 60
pause
exit /b 0

:fail
echo.
echo [DUNG] Co loi o tren. Chep nguyen thong bao gui Claude.
pause
exit /b 1
