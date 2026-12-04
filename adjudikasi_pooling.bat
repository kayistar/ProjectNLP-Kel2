@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Adjudikasi Pooling - WarisAI

echo ============================================================
echo  ADJUDIKASI POOLING / STRUCTURE-AWARE (60 baris)
echo ============================================================
echo  File A  : benchmark\pooling_annotator_A.csv
echo  File B  : benchmark\pooling_annotator_B.csv
echo  Log     : benchmark\disagreement_log_pooling.csv
echo  Qrels   : benchmark\qrels_pooling.tsv
echo ============================================================
echo.

python src\eval\adjudicate_cli.py ^
  --file-a benchmark\pooling_annotator_A.csv ^
  --file-b benchmark\pooling_annotator_B.csv ^
  --log benchmark\disagreement_log_pooling.csv ^
  --qrels benchmark\qrels_pooling.tsv %*

echo.
echo ============================================================
echo  Sesi selesai. Progres tersimpan otomatis.
echo  Tekan tombol apa saja untuk menutup jendela ini.
echo ============================================================
pause >nul
