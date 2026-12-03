"""Usage : python scripts/prepare_data.py [--max-talks 2] [--cookies cookies.txt]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.prepare import prepare

p = argparse.ArgumentParser()
p.add_argument("--max-talks", type=int, help="nombre de talks par split (essai rapide)")
p.add_argument("--cookies", help="cookies YouTube si le téléchargement est bloqué")
p.add_argument("--no-download", action="store_true", help="fichiers déjà présents")
a = p.parse_args()
prepare(cookies=a.cookies, download=not a.no_download, max_talks=a.max_talks)
