@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Evaluasi Fairpool Dev

echo ============================================================
echo  EVALUASI A1/A2 - QRELS FAIRPOOL DEV
echo ============================================================
echo  Qrels : benchmark\qrels_fairpool_dev.tsv
echo  Output: runs\retrieval_ablation_fairpool.json
echo ============================================================
echo.

python src\eval\eval_retrieval.py ^
  --qrels benchmark\qrels_fairpool_dev.tsv ^
  --out runs\retrieval_ablation_fairpool.json %*

echo.
echo ============================================================
echo  Evaluasi selesai.
echo  Tekan tombol apa saja untuk menutup jendela ini.
echo ============================================================
pause >nul
