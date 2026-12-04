@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Anotasi Q_052 - Anotator B

echo ============================================================
echo  ANOTASI Q_052 (BUKTI / SILSILAH) - ANOTATOR B
echo ============================================================
echo  File : benchmark\q052_deep_annotator_B.csv
echo  Baris: 20 kandidat
echo ============================================================
echo.

python src\eval\annotate_cli.py --file benchmark\q052_deep_annotator_B.csv %*

echo.
echo ============================================================
echo  Sesi selesai. Progres tersimpan otomatis.
echo  Tekan tombol apa saja untuk menutup jendela ini.
echo ============================================================
pause >nul
