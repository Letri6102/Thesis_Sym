@echo off
setlocal
rem Ban giao V2 cho Colab: dong goi run V2 do (partial_v2_...) va run xong (v2_...) vao pc_runs\upload.
rem Run do duoc danh dau HANDED_OFF: may nay KHONG train tiep run do cho toi khi nhan ban moi ve.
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
echo Phai DONG cua so train V2 truoc khi ban giao (bam X hoac Ctrl+C trong cua so do).
choice /c YN /m "Da dong cua so train V2 chua"
if errorlevel 2 (echo Dong cua so train roi chay lai file nay. & pause & exit /b 1)
"%VPY%" pc\train_v2_run.py send --old-session-dead || goto :fail
echo.
echo Chep TAT CA file v2_* va partial_v2_* trong %REPO%\pc_runs\upload ve may ca nhan, keo vao MyDrive/Sym/upload/,
echo roi chay notebook Train_V2_Colab (cell I2 roi cell V). Chi xoa zip o day sau khi cell I2 bao DA NHAP.
explorer "%REPO%\pc_runs\upload"
pause
exit /b 0

:fail
echo.
echo [DUNG] Co loi o tren. Chep nguyen thong bao gui Claude.
pause
exit /b 1
