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
    python data_pipeline/validate_index_holdout.py --m2 click_rate_hz
"""
import os
import sys
import csv
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config/audio_io

import numpy as np

from config import SPLITS_DIR, CLICK_BAND_HZ, REFERENCE_BAND_HZ
from audio_io import try_load_wav
import feeding_intensity as fi

REGIMENES = [
    ("aireador OFF", "repose", "eating"),
    ("aireador ON", "repose_aireation", "eating_aireation"),
]

# Candidatas de bandas a comparar, ademas de la configuracion actual de config.py.
# Salen del barrido de sweep_click_bands.py (31/08/2026), que las dejo empatadas en
# AUC bajo aireador (0.921 vs 0.923) pero separadas en exactitud balanceada. El
# barrido elige la mejor de 150 combinaciones sobre el dataset completo, asi que ese
# ranking es optimista por construccion: aqui se arbitra fuera de muestra.
CANDIDATAS_EXTRA = [
    ((5000, 12000), (2000, 4000)),
    ((8000, 16000), (2000, 4000)),
]


def nombre_banda(par):
    (c0, c1), (r0, r1) = par
    return (f"{c0/1000:g}-{c1/1000:g}k / {r0/1000:g}-{r1/1000:g}k")


def parse_candidatas(texto):
    """'5000-12000/2000-4000,8000-16000/2000-4000' -> lista de pares de bandas."""
    pares = []
    for trozo in texto.split(","):
        num, den = trozo.strip().split("/")
        lo1, hi1 = (float(v) for v in num.split("-"))
        lo2, hi2 = (float(v) for v in den.split("-"))
        pares.append(((lo1, hi1), (lo2, hi2)))
    return pares


def cargar_split(nombre, incluir_sinteticos):
    path = os.path.join(SPLITS_DIR, f"{nombre}.csv")
    if not os.path.exists(path):
        raise SystemExit(f"No existe {path}. Corre split_dataset.py primero.")
    with open(path, newline="", encoding="utf-8") as fh:
        filas = list(csv.DictReader(fh))
    if not incluir_sinteticos:
        filas = [r for r in filas if r.get("source") != "synthetic"]
    return filas


def medir(filas, nombre, candidatas):
    """Mide el indice para VARIAS combinaciones de bandas leyendo cada clip una
    sola vez (la lectura del wav domina el costo, no el calculo).

    Devuelve {nombre_de_banda: [metricas por clip]}, de forma que calibrar() y
    aplicar() siguen recibiendo la misma lista plana de siempre.

    intensity_from_array lee CLICK_BAND_HZ/REFERENCE_BAND_HZ como globales del
    modulo feeding_intensity, asi que se reasignan ahi antes de cada llamada y se
    restauran al final. No se toca config.py: esto es una medicion, no un cambio
    de configuracion."""
    total = len(filas)
    print(f"  midiendo {nombre} ({total} clips reales, {len(candidatas)} combinaciones)...")
    step = max(1, total // 20)
    out = {nombre_banda(c): [] for c in candidatas}
    orig = (fi.CLICK_BAND_HZ, fi.REFERENCE_BAND_HZ)
    try:
        for i, r in enumerate(filas, start=1):
            x, sr = try_load_wav(r["file"])
            if x is not None:
                for cand in candidatas:
                    fi.CLICK_BAND_HZ, fi.REFERENCE_BAND_HZ = cand
                    m = fi.intensity_from_array(x, sr)
                    m["label"] = r["label"]
                    out[nombre_banda(cand)].append(m)
            if i % step == 0 or i == total:
                print(f"    [{i}/{total}] {100*i/total:.0f}%")
    finally:
        fi.CLICK_BAND_HZ, fi.REFERENCE_BAND_HZ = orig
    return out


def calibrar(datos, et_neg, et_pos, max_fp, n_grid=60, m1="ratio_db", m2="pct_active"):
    """Elige el par de umbrales (m1, m2) que maximiza deteccion sujeto a falsos
    positivos <= max_fp. Solo mira los datos que se le pasen."""
    neg = [d for d in datos if d["label"] == et_neg]
    pos = [d for d in datos if d["label"] == et_pos]
    if not neg or not pos:
        return None
    n1 = np.array([d[m1] for d in neg]); p1 = np.array([d[m1] for d in pos])
    n2 = np.array([d[m2] for d in neg]); p2 = np.array([d[m2] for d in pos])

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


def aplicar(datos, et_neg, et_pos, t1, t2, m1="ratio_db", m2="pct_active"):
    neg = [d for d in datos if d["label"] == et_neg]
    pos = [d for d in datos if d["label"] == et_pos]
    if not neg or not pos:
        return None
    fp = float(np.mean([(d[m1] >= t1) and (d[m2] >= t2) for d in neg]))
    tp = float(np.mean([(d[m1] >= t1) and (d[m2] >= t2) for d in pos]))
    return tp, fp, len(neg), len(pos)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-fp", type=float, default=0.01,
                     help="tope de falsos positivos al calibrar (default 0.01 = 1%%)")
    ap.add_argument("--incluir-sinteticos", action="store_true",
                     help="incluye los clips sinteticos (por defecto se ignoran)")
    ap.add_argument("--candidatas", default=None,
                     help="bandas a comparar ademas de la actual, ej. "
                          "'5000-12000/2000-4000,8000-16000/2000-4000'")
    ap.add_argument("--m1", default="ratio_db", help="primera metrica a combinar (default ratio_db)")
    ap.add_argument("--m2", default="pct_active",
                     help="segunda metrica a combinar (default pct_active). Ej. --m2 click_rate_hz")
    args = ap.parse_args()

    actual = (tuple(CLICK_BAND_HZ), tuple(REFERENCE_BAND_HZ))
    extra = parse_candidatas(args.candidatas) if args.candidatas else CANDIDATAS_EXTRA
    candidatas = [actual] + [c for c in extra if c != actual]

    print(f"SPLITS_DIR = {SPLITS_DIR}")
    print(f"Tope de falsos positivos al calibrar: {args.max_fp*100:.0f}%")
    print(f"Metricas: {args.m1}  Y  {args.m2}")
    print(f"Bandas comparadas (la primera es la de config.py):")
    for c in candidatas:
        print(f"  - {nombre_banda(c)}")
    print()

    train = medir(cargar_split("train", args.incluir_sinteticos), "train", candidatas)
    test = medir(cargar_split("test", args.incluir_sinteticos), "test", candidatas)

    print("\n" + "=" * 74)
    print("Umbrales calibrados SOLO con train, medidos SOLO en test")
    print("=" * 74)

    resumen = {}
    for regimen, et_neg, et_pos in REGIMENES:
        print(f"\n=== {regimen} ===")
        for cand in candidatas:
            clave = nombre_banda(cand)
            etiqueta = clave + ("  (actual)" if cand == actual else "")
            print(f"\n--- bandas {etiqueta} ---")
            cal = calibrar(train[clave], et_neg, et_pos, args.max_fp, m1=args.m1, m2=args.m2)
            if cal is None:
                print("  [aviso] falta alguna clase en train, se omite")
                continue
            tp_tr, fp_tr, t1, t2 = cal
            print(f"  Umbrales (de train):  {args.m1} >= {t1:.2f}   Y   {args.m2} >= {t2:.2f}")
            print(f"    en TRAIN:  FP={fp_tr*100:5.1f}%   deteccion={tp_tr*100:5.1f}%   (in-sample, optimista)")

            res = aplicar(test[clave], et_neg, et_pos, t1, t2, m1=args.m1, m2=args.m2)
            if res is None:
                print("    en TEST:   [aviso] falta alguna clase en test")
                continue
            tp_te, fp_te, n_neg, n_pos = res
            print(f"    en TEST:   FP={fp_te*100:5.1f}%   deteccion={tp_te*100:5.1f}%   "
                  f"(n={n_neg} sin eating, n={n_pos} con eating)  <- ESTE es el numero honesto")
            resumen[(regimen, clave)] = (tp_te, fp_te)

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

    if resumen:
        print("\n" + "=" * 74)
        print("RESUMEN EN TEST (deteccion / falsos positivos)")
        print("=" * 74)
        for regimen, _n, _p in REGIMENES:
            filas = [(nombre_banda(c), resumen.get((regimen, nombre_banda(c)))) for c in candidatas]
            filas = [(k, v) for k, v in filas if v is not None]
            if not filas:
                continue
            print(f"\n  {regimen}")
            print(f"    {'bandas':>18s} {'deteccion':>10s} {'FP':>8s}")
            for k, (tp, fp) in filas:
                marca = "  (actual)" if k == nombre_banda(actual) else ""
                print(f"    {k:>18s} {tp*100:9.1f}% {fp*100:7.1f}%{marca}")
        print("\n  Gana la que mas detecte SIN subir los falsos positivos. Si la actual")
        print("  aguanta, el barrido estaba midiendo ruido y no hay que cambiar nada.")

    print("\nCompara la columna de TEST contra la matriz de confusion de model/evaluate.py:")
    print("ambos usan los mismos splits, asi que ahora si son numeros comparables.")


if __name__ == "__main__":
    main()
