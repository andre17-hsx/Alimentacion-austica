"""
Cruza eating_false_positives_<split>.csv (de list_eating_false_positives.py)
contra splits/<split>.csv para ver si los falsos positivos de "eating" en
repose_aireation se concentran en sesiones/hidrofonos especificos (probable
mal etiquetado, ej. alimentacion real no registrada en esa sesion) o estan
repartidos parejo en todo el dataset (mas consistente con que el modelo este
mal calibrado en general, no un problema de etiquetas puntuales).

No corre el modelo de nuevo -- solo cruza los 2 CSV, es instantaneo.

Uso (desde la raiz del repo):
    python model/analyze_false_positive_sessions.py               # test.csv
    python model/analyze_false_positive_sessions.py --split val   # val.csv
"""
import os
import sys
import csv
import argparse
import statistics
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config

from config import SPLITS_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--min-clips", type=int, default=5,
                     help="ignora sesiones con menos de este numero de clips de repose_aireation (default 5)")
    args = ap.parse_args()

    split_csv = os.path.join(SPLITS_DIR, f"{args.split}.csv")
    fp_csv = os.path.join(SPLITS_DIR, f"eating_false_positives_{args.split}.csv")

    if not os.path.exists(split_csv):
        raise SystemExit(f"No existe {split_csv}. Corre split_dataset.py primero.")
    if not os.path.exists(fp_csv):
        raise SystemExit(f"No existe {fp_csv}. Corre list_eating_false_positives.py --split {args.split} primero.")

    with open(split_csv, newline="", encoding="utf-8") as fh:
        split_rows = list(csv.DictReader(fh))
    with open(fp_csv, newline="", encoding="utf-8") as fh:
        fp_files = {r["file"] for r in csv.DictReader(fh)}

    totals = defaultdict(int)
    fps = defaultdict(int)
    for r in split_rows:
        if r["label"] != "repose_aireation":
            continue
        key = (r["session"], r["hydrophone"])
        totals[key] += 1
        if r["file"] in fp_files:
            fps[key] += 1

    rows_out = []
    for key, total in totals.items():
        fp = fps.get(key, 0)
        rate = 100 * fp / total
        rows_out.append((key[0], key[1], total, fp, rate))
    rows_out.sort(key=lambda r: -r[4])

    print(f"{'sesion':14s} {'hidrofono':10s} {'total':>6s} {'falsos_pos':>11s} {'tasa':>7s}")
    for session, hid, total, fp, rate in rows_out:
        flag = "  <-- revisar" if rate >= 70 else ""
        print(f"{session:14s} {hid:10s} {total:6d} {fp:11d} {rate:6.1f}%{flag}")

    rates = [r[4] for r in rows_out if r[2] >= args.min_clips]
    if len(rates) >= 2:
        mean = statistics.mean(rates)
        std = statistics.pstdev(rates)
        print(f"\nTasa promedio por sesion (con >={args.min_clips} clips): {mean:.1f}%  "
              f"desviacion estandar: {std:.1f}%")
        if std > mean * 0.5:
            print("Desviacion alta respecto al promedio: los falsos positivos se concentran en pocas")
            print("sesiones -- revisa primero las marcadas '<-- revisar' arriba (probable mal etiquetado).")
        else:
            print("Desviacion baja: el patron esta bastante parejo en todo el dataset -- mas")
            print("consistente con que el modelo este mal calibrado en general, no con etiquetas puntuales.")
    else:
        print("\nNo hay suficientes sesiones con datos para calcular una tendencia confiable.")


if __name__ == "__main__":
    main()
