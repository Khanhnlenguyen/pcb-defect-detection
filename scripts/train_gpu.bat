@echo off
rem Huan luyen tren may Windows co card NVIDIA. Bam dup file nay de chay.
rem Can: Python 3.10 tro len, thu muc DSPCBSD va HRIPCB nam o thu muc goc cua project.
rem Doi thong so: sua cac dong duoi day, hoac dat bien truoc khi chay, vi du: set MODEL=yolov8n.pt
setlocal
if not defined MODEL set "MODEL=yolov8s.pt"
if not defined IMGSZ set "IMGSZ=640"
if not defined EPOCHS set "EPOCHS=80"
if not defined BATCH set "BATCH=16"
if not defined DEVICE set "DEVICE=0"
if not defined NAME set "NAME=pcb10_gpu"
if not defined TORCH_INDEX set "TORCH_INDEX=https://download.pytorch.org/whl/cu126"
rem Hien dung tieng Viet, ke ca khi ghi ra file.
chcp 65001 >nul
set "PYTHONUTF8=1"

cd /d "%~dp0.."
if exist .venv\Scripts\activate.bat goto :co_moi_truong
python -m venv .venv || goto :loi
:co_moi_truong
call .venv\Scripts\activate.bat
python -m pip install -q --upgrade pip || goto :loi
python -m pip install -q torch torchvision --index-url %TORCH_INDEX% || goto :loi
python -m pip install -q -e .[train] || goto :loi

if /i "%DEVICE%"=="cpu" goto :du_lieu
python -c "import sys, torch; sys.exit(not torch.cuda.is_available())"
if errorlevel 1 (
  echo Khong tim thay GPU NVIDIA. Cap nhat driver roi chay lai.
  goto :loi
)

:du_lieu
if exist data\pcb10\data.yaml goto :huan_luyen
pcbdefect prepare --raw . --out data\pcb10 || goto :loi

:huan_luyen
pcbdefect train --model %MODEL% --epochs %EPOCHS% --imgsz %IMGSZ% --batch %BATCH% --device %DEVICE% --name %NAME% || goto :loi

echo.
echo Huan luyen xong. Trong so tot nhat: runs\%NAME%\weights\best.pt
echo Dua vao web va do lai, chay hai lenh sau:
echo   .venv\Scripts\pcbdefect export runs\%NAME%\weights\best.pt --imgsz %IMGSZ%
echo   .venv\Scripts\pcbdefect evaluate
if not defined CI pause
exit /b 0

:loi
echo.
echo Co loi, xem thong bao phia tren.
if not defined CI pause
exit /b 1
