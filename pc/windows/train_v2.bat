@echo off
setlocal EnableExtensions
rem Train V2 (de cuong 9, khoa 30/11) tren may 5090. Chi chay sau khi du 18 run V1: runner tu kiem.
rem Dung chung moi truong va du lieu voi train_data_co_san.bat (chay file do it nhat mot lan truoc).
rem Chay lai file nay de lam tiep: lan 1 chay thu 1 epoch, lan 2 tro di train. Bi ngat thi run do se resume.
set "SRC=D:\KLTN_Khang\DISFA_Data"
set "SEEDS=0 1 2"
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
echo === 1/4 Manifest V2 tu nhan goc (chi doc %SRC%\ActionUnit_Labels)
"%VPY%" pc\train_v2_run.py manifest --data "%DATA%" --labels "%SRC%\ActionUnit_Labels" || goto :fail
echo === 2/4 Nhan ban giao V1 va V2 trong %ROOT%\nhan (khong co thi bo qua)
if not exist "%ROOT%\nhan" mkdir "%ROOT%\nhan"
"%VPY%" pc\train_18_run.py receive --data "%DATA%" --src "%ROOT%\nhan" || goto :fail
"%VPY%" pc\train_v2_run.py receive --src "%ROOT%\nhan" || goto :fail
if exist "%ROOT%\smoke_v2_ok.txt" goto :train
echo === 3/4 Chay thu 1 epoch base2 + sacon (fold 2, seed 0)
"%VPY%" pc\train_v2_run.py smoke --data "%DATA%" || goto :fail
echo ok> "%ROOT%\smoke_v2_ok.txt"
echo.
echo SMOKE V2 OK. Gui Claude cac dong ket qua o tren, roi chay lai file nay de bat dau train.
pause
exit /b 0

:train
echo === 4/4 Train V2 seed %SEEDS%. Bi ngat thi chay lai file nay: run do se resume.
echo Ngat UltraViewer khong sao, nhung KHONG dong cua so nay va KHONG sign out may.
"%VPY%" pc\train_v2_run.py train --data "%DATA%" --seeds %SEEDS% || goto :fail
echo === Refit V2 (dong b): base2 + sacon train lai tren du 18 subject, dung o epoch E cua run (a)
"%VPY%" pc\train_v2_run.py refit --data "%DATA%" --seeds %SEEDS% || goto :fail
"%VPY%" pc\train_v2_run.py status
echo.
echo XONG. Zip ket qua: %REPO%\pc_runs\upload (v2_*, v2refit_*). Chep ve may ca nhan, keo vao MyDrive/Sym/upload/, chay cell I2.
echo Muon chuyen sang Colab giua chung: dong cua so nay roi chay pc\windows\ban_giao_v2.bat.
pause
exit /b 0

:fail
echo.
echo [DUNG] Co loi o tren. Chep nguyen thong bao gui Claude.
pause
exit /b 1
