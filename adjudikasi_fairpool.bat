@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Adjudikasi Fairpool Dev

echo ============================================================
echo  ADJUDIKASI FAIRPOOL DEV
echo ============================================================
echo  File A : benchmark\fairpool_dev_annotator_A.csv
echo  File B : benchmark\fairpool_dev_annotator_B.csv
echo  Log    : benchmark\disagreement_log_fairpool_dev.csv
echo  Qrels  : benchmark\qrels_fairpool_dev.tsv
echo ============================================================
echo.

python src\eval\adjudicate_cli.py ^
  --file-a benchmark\fairpool_dev_annotator_A.csv ^
  --file-b benchmark\fairpool_dev_annotator_B.csv ^
  --log benchmark\disagreement_log_fairpool_dev.csv ^
  --qrels benchmark\qrels_fairpool_dev.tsv %*

echo.
echo ============================================================
echo  Sesi selesai. Progres tersimpan otomatis.
echo  Tekan tombol apa saja untuk menutup jendela ini.
echo ============================================================
pause >nul
