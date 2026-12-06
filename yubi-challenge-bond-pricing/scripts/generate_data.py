"""Regenerate data/*.csv deterministically:  python scripts/generate_data.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from yubi_bonds import data

d = os.path.join(os.path.dirname(__file__), "..", "data")
data.write_term_sheets(os.path.join(d, "bonds_sample.csv"), data.generate_term_sheets(5000, seed=20261206))
data.write_curve(os.path.join(d, "curve.csv"))
p, q = data.generate_rfq(2000, seed=7)
data.write_rfq(os.path.join(d, "rfq_sample.csv"), p, q)
print("data regenerated")
