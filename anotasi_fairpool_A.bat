@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Anotasi Fairpool Dev - Anotator A

echo ============================================================
echo  ANOTASI FAIRPOOL DEV - ANOTATOR A
echo ============================================================
echo  File : benchmark\fairpool_dev_annotator_A.csv
echo  Baris: 349 (105 sudah berlabel, 244 baru)
echo ============================================================
echo.

python src\eval\annotate_cli.py --file benchmark\fairpool_dev_annotator_A.csv %*

echo.
echo ============================================================
echo  Sesi selesai. Progres tersimpan otomatis.
echo  Tekan tombol apa saja untuk menutup jendela ini.
echo ============================================================
pause >nul
