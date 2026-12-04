@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Adjudikasi Q_052

echo ============================================================
echo  ADJUDIKASI Q_052 (BUKTI / SILSILAH)
echo ============================================================
echo  File A : benchmark\q052_deep_annotator_A.csv
echo  File B : benchmark\q052_deep_annotator_B.csv
echo  Log    : benchmark\disagreement_log_q052_deep.csv
echo  Qrels  : benchmark\qrels_q052_deep.tsv
echo ============================================================
echo.

python src\eval\adjudicate_cli.py ^
  --file-a benchmark\q052_deep_annotator_A.csv ^
  --file-b benchmark\q052_deep_annotator_B.csv ^
  --log benchmark\disagreement_log_q052_deep.csv ^
  --qrels benchmark\qrels_q052_deep.tsv %*

echo.
echo ============================================================
echo  Sesi selesai. Progres tersimpan otomatis.
echo  Tekan tombol apa saja untuk menutup jendela ini.
echo ============================================================
pause >nul
