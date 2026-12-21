"""Kompatibilitas: adjudikasi interaktif sekarang ada di adjudicate_cli.py.

Script ini dulu otomatis memakai max(label_A, label_B) untuk disagreement.
Perilaku itu dihapus karena keputusan akhir harus ditinjau manusia. Jalankan
script ini (atau adjudicate_cli.py) untuk membuka CLI adjudikasi.
"""

import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from adjudicate_cli import main  # noqa: E402


if __name__ == "__main__":
    main()
