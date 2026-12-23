@echo off
rem Huan luyen tren may Windows co card NVIDIA. Bam dup file nay de chay.
rem Can: Python 3.10 tro len, thu muc DSPCBSD va HRIPCB nam o thu muc goc cua project.
rem Doi mo hinh hoac kich thuoc anh: sua hai dong duoi day.
set MODEL=yolov8s.pt
set IMGSZ=640

cd /d "%~dp0.."
if not exist .venv ( python -m venv .venv || goto :loi )
call .venv\Scripts\activate.bat
python -m pip install -q --upgrade pip
pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu126 || goto :loi
pip install -q -e .[train] || goto :loi
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || ( echo Khong tim thay GPU NVIDIA. Cap nhat driver roi chay lai. & goto :loi )

if not exist data\pcb10\data.yaml ( pcbdefect prepare --raw . --out data\pcb10 || goto :loi )
pcbdefect train --model %MODEL% --epochs 80 --imgsz %IMGSZ% --batch 16 --device 0 --name pcb10_gpu || goto :loi
echo.
echo Huan luyen xong. Trong so nam trong thu muc runs, file pcb10_gpu\weights\best.pt
echo Buoc tiep theo: pcbdefect export duong_dan_best.pt --imgsz %IMGSZ%   roi   pcbdefect evaluate
pause
exit /b 0

:loi
echo.
echo Co loi, xem thong bao phia tren.
pause
exit /b 1
