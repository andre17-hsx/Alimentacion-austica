"""
Valida el indice de intensidad con separacion train/test REAL: calibra los
umbrales usando SOLO splits/train.csv y los mide sobre splits/test.csv.

Por que existe -- correccion metodologica: combine_intensity_metrics.py calibra
y mide sobre los mismos clips (lee las carpetas de clase directamente). Eso
produce numeros IN-SAMPLE, optimistas por construccion: el umbral se elige para
que funcione bien justo en los datos donde se mide. Los "FP 0.7% con 87-97% de
deteccion" que reportamos salieron asi, y no son comparables con los del modelo,
que si se mide en un test set separado por sesion.

Este script usa los mismos splits que el modelo (generados por split_dataset.py,
agrupados por sesion para que no haya fuga), asi que su resultado SI se puede
comparar de frente contra la matriz de confusion de evaluate.py.

Por defecto ignora los clips sinteticos: son mezclas artificiales y el indice
debe calibrarse sobre audio real.

Uso (desde la raiz del repo):
    python data_pipeline/validate_index_holdout.py
    python data_pipeline/validate_index_holdout.py --max-fp 0.02
"""
import os
import sys
import csv
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config/audio_io

import numpy as np

from config import SPLITS_DIR
from audio_io import try_load_wav
from feeding_intensity import intensity_from_array

REGIMENES = [
    ("aireador OFF", "repose", "eating"),
    ("aireador ON", "repose_aireation", "eating_aireation"),
]


def cargar_split(nombre, incluir_sinteticos):
    path = os.path.join(SPLITS_DIR, f"{nombre}.csv")
    if not os.path.exists(path):
        raise SystemExit(f"No existe {path}. Corre split_dataset.py primero.")
    with open(path, newline="", encoding="utf-8") as fh:
        filas = list(csv.DictReader(fh))
    if not incluir_sinteticos:
        filas = [r for r in filas if r.get("source") != "synthetic"]
    return filas


def medir(filas, nombre):
    total = len(filas)
    print(f"  midiendo {nombre} ({total} clips reales)...")
    step = max(1, total // 20)
    out = []
    for i, r in enumerate(filas, start=1):
        x, sr = try_load_wav(r["file"])
        if x is not None:
            m = intensity_from_array(x, sr)
            m["label"] = r["label"]
            out.append(m)
        if i % step == 0 or i == total:
            print(f"    [{i}/{total}] {100*i/total:.0f}%")
    return out


def calibrar(datos, et_neg, et_pos, max_fp, n_grid=60):
    """Elige el par de umbrales (ratio_db, pct_active) que maximiza deteccion
    sujeto a falsos positivos <= max_fp. Solo mira los datos que se le pasen."""
    neg = [d for d in datos if d["label"] == et_neg]
    pos = [d for d in datos if d["label"] == et_pos]
    if not neg or not pos:
        return None
    n1 = np.array([d["ratio_db"] for d in neg]); p1 = np.array([d["ratio_db"] for d in pos])
    n2 = np.array([d["pct_active"] for d in neg]); p2 = np.array([d["pct_active"] for d in pos])

    q = np.linspace(0, 100, n_grid)
    c1 = np.unique(np.percentile(np.concatenate([n1, p1]), q))
    c2 = np.unique(np.percentile(np.concatenate([n2, p2]), q))

    mejor = None
    for t1 in c1:
        no1, po1 = n1 >= t1, p1 >= t1
        for t2 in c2:
            fp = float(np.mean(no1 & (n2 >= t2)))
            if fp > max_fp:
                continue
            tp = float(np.mean(po1 & (p2 >= t2)))
            if mejor is None or tp > mejor[0]:
                mejor = (tp, fp, float(t1), float(t2))
    return mejor


def aplicar(datos, et_neg, et_pos, t1, t2):
    neg = [d for d in datos if d["label"] == et_neg]
    pos = [d for d in datos if d["label"] == et_pos]
    if not neg or not pos:
        return None
    fp = float(np.mean([(d["ratio_db"] >= t1) and (d["pct_active"] >= t2) for d in neg]))
    tp = float(np.mean([(d["ratio_db"] >= t1) and (d["pct_active"] >= t2) for d in pos]))
    return tp, fp, len(neg), len(pos)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-fp", type=float, default=0.01,
                     help="tope de falsos positivos al calibrar (default 0.01 = 1%%)")
    ap.add_argument("--incluir-sinteticos", action="store_true",
                     help="incluye los clips sinteticos (por defecto se ignoran)")
    args = ap.parse_args()

    print(f"SPLITS_DIR = {SPLITS_DIR}")
    print(f"Tope de falsos positivos al calibrar: {args.max_fp*100:.0f}%\n")

    train = medir(cargar_split("train", args.incluir_sinteticos), "train")
    test = medir(cargar_split("test", args.incluir_sinteticos), "test")

    print("\n" + "=" * 74)
    print("Umbrales calibrados SOLO con train, medidos SOLO en test")
    print("=" * 74)

    for regimen, et_neg, et_pos in REGIMENES:
        print(f"\n--- {regimen} ---")
        cal = calibrar(train, et_neg, et_pos, args.max_fp)
        if cal is None:
            print("  [aviso] falta alguna clase en train, se omite")
            continue
        tp_tr, fp_tr, t1, t2 = cal
        print(f"  Umbrales (de train):  ratio_db >= {t1:.2f}   Y   pct_active >= {t2:.2f}")
        print(f"    en TRAIN:  FP={fp_tr*100:5.1f}%   deteccion={tp_tr*100:5.1f}%   (in-sample, optimista)")

        res = aplicar(test, et_neg, et_pos, t1, t2)
        if res is None:
            print("    en TEST:   [aviso] falta alguna clase en test")
            continue
        tp_te, fp_te, n_neg, n_pos = res
        print(f"    en TEST:   FP={fp_te*100:5.1f}%   deteccion={tp_te*100:5.1f}%   "
              f"(n={n_neg} sin eating, n={n_pos} con eating)  <- ESTE es el numero honesto")

        d_det = (tp_te - tp_tr) * 100   # positivo = mejor en test
        d_fp = (fp_te - fp_tr) * 100    # positivo = peor en test
        verbo_det = "sube" if d_det >= 0 else "baja"
        verbo_fp = "suben" if d_fp >= 0 else "bajan"
        print(f"    De train a test: la deteccion {verbo_det} {abs(d_det):.1f} puntos, "
              f"los FP {verbo_fp} {abs(d_fp):.1f} puntos.")
        if d_fp > 3:
            print("    [ojo] los falsos positivos se disparan fuera de train: los umbrales estan")
            print("          sobreajustados. En el lazo de control esto significa mas")
            print("          sobrealimentacion de la esperada -- NO uses estos umbrales todavia.")
        elif abs(d_det) > 10:
            print("    [ojo] la deteccion cambia mucho entre train y test: la calibracion es")
            print("          inestable. Calibra con mas datos antes de fijar un punto de operacion.")
        else:
            print("    Se sostiene bien de train a test: los umbrales generalizan.")

    print("\nCompara la columna de TEST contra la matriz de confusion de model/evaluate.py:")
    print("ambos usan los mismos splits, asi que ahora si son numeros comparables.")


if __name__ == "__main__":
    main()
