"""Held–Karp referenciaértékek kiszámítása és összevetése a feladatban megadott célértékekkel.

Használat:  python src/verify_targets.py [--write]
  --write : a számolt értékeket beírja a data/opt_values.json "computed_km" mezőibe
"""
import json
import os
import sys

from distances import dist_matrix, load_cities, tour_length
from held_karp import held_karp_np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA = os.path.join(ROOT, "data")
TOL = 0.05 #km


def main(write=False):
    path = os.path.join(DATA, "opt_values.json")
    with open(path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    print(f"{'példány':10} {'n':>3} {'számolt [km]':>13} {'cél [km]':>10}  állapot")
    for key, ent in cfg.items():
        if key.startswith("_"):
            continue
        names, coords = load_cities(os.path.join(DATA, ent["file"]))
        D = dist_matrix(coords)
        L, tour = held_karp_np(D)
        assert abs(tour_length(tour, D) - L) < 1e-6
        ent["computed_km"] = round(L, 2)
        tgt = ent["target_km"]
        if tgt is None:
            status = "nincs célérték"
        elif abs(L - tgt) <= TOL:
            status = "EGYEZIK"
        else:
            status = f"ELTÉR ({L - tgt:+.1f} km) – a városlista nem azonos a feladatéval?"
        print(f"{key:10} {len(coords):>3} {L:>13.2f} {tgt if tgt else '-':>10}  {status}")
    if write:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh, ensure_ascii=False, indent=2)
        print("computed_km mezők frissítve:", os.path.normpath(path))


if __name__ == "__main__":
    main(write="--write" in sys.argv)
