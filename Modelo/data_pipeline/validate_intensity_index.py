"""
Valida y calibra el indice de intensidad (feeding_intensity.py) contra TODO el
dataset ya etiquetado. Este es el chequeo que decide si el indice sirve de verdad
o si la separacion que vimos en la muestra chica (11 clips) fue suerte.

No entrena nada ni carga TensorFlow -- es numpy/scipy puro, se puede correr
mientras el servidor hace otras cosas.

Punto clave del analisis: el indice NO es comparable entre regimenes de aireador
(sin aireador el piso de ruido es bajisimo y cualquier fluctuacion cuenta como
actividad). Por eso todo se reporta SEPARADO por regimen:
  - aireador OFF: ultramix_repose  vs  ultramix_eating
  - aireador ON:  ultramix_repose_aireation  vs  ultramix_eating_aireation_real
Aqui el regimen se toma de la etiqueta (que ya conocemos); en produccion se
tomaria de AireadorDetector o de la cabeza "aireador" del modelo.

Uso (desde la raiz del repo):
    python data_pipeline/validate_intensity_index.py
    python data_pipeline/validate_intensity_index.py --limit 300   # corrida rapida
    python data_pipeline/validate_intensity_index.py --out-csv intensidad.csv
"""
import os
import sys
import csv
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config/audio_io

import numpy as np

from config import (
    ROOT_DIR, CLASS_EATING, CLASS_REPOSE, CLASS_REPOSE_AIREATION,
    CLASS_EATING_AIREATION_REAL, INTENSITY_ACTIVE_DB,
)
from audio_io import list_class_wavs, try_load_wav, session_key_from_path, sample_paths
from feeding_intensity import intensity_from_array


def filtrar_sesiones(paths, excluir):
    """Quita los clips de las sesiones indicadas. Permite probar hipotesis sobre
    datos sospechosos SIN mover ni borrar archivos: si al excluir una sesion los
    numeros mejoran mucho, esa sesion estaba contaminando la calibracion."""
    if not excluir:
        return paths, 0
    excluir = {s.strip() for s in excluir.split(",") if s.strip()}
    quedan = [p for p in paths if session_key_from_path(p) not in excluir]
    return quedan, len(paths) - len(quedan)

# (carpeta, etiqueta, aireador_on, hay_eating)
CLASES = [
    (CLASS_REPOSE, "repose", False, False),
    (CLASS_EATING, "eating", False, True),
    (CLASS_REPOSE_AIREATION, "repose_aireation", True, False),
    (CLASS_EATING_AIREATION_REAL, "eating_aireation", True, True),
]


def medir_clase(folder, etiqueta, limit=None, excluir_sesiones=None):
    """Devuelve lista de dicts con las metricas de cada clip legible de la clase."""
    paths = list_class_wavs(ROOT_DIR, folder)
    paths, n_excl = filtrar_sesiones(paths, excluir_sesiones)
    if n_excl:
        print(f"  [{etiqueta}] {n_excl} clip(s) excluido(s) por sesion")
    if limit:
        paths = sample_paths(paths, limit)
    total = len(paths)
    if total == 0:
        print(f"  [aviso] {folder}: 0 archivos")
        return []

    print(f"  midiendo {etiqueta} ({total} clips)...")
    step = max(1, total // 20)
    filas, saltados = [], 0
    for i, p in enumerate(paths, start=1):
        x, sr = try_load_wav(p)
        if x is None:
            saltados += 1
        else:
            m = intensity_from_array(x, sr)
            m["file"] = p
            m["label"] = etiqueta
            filas.append(m)
        if i % step == 0 or i == total:
            print(f"    [{i}/{total}] {100*i/total:.0f}%")
    if saltados:
        print(f"    [aviso] {saltados} archivo(s) corrupto(s) saltado(s)")
    return filas


def resumen(vals, nombre):
    if len(vals) == 0:
        print(f"  {nombre:24s} sin datos")
        return
    p = np.percentile(vals, [10, 25, 50, 75, 90])
    print(f"  {nombre:24s} n={len(vals):5d}  media={np.mean(vals):6.2f}  sd={np.std(vals):5.2f}  "
          f"p10={p[0]:5.2f}  p25={p[1]:5.2f}  p50={p[2]:5.2f}  p75={p[3]:5.2f}  p90={p[4]:5.2f}")


def auc(neg, pos):
    """Area bajo la curva ROC via rangos (Mann-Whitney). 0.5 = sin poder de
    separacion, 1.0 = separacion perfecta."""
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    todos = np.concatenate([neg, pos])
    rangos = np.argsort(np.argsort(todos)) + 1.0
    r_pos = np.sum(rangos[len(neg):])
    n1, n2 = len(pos), len(neg)
    return (r_pos - n1 * (n1 + 1) / 2.0) / (n1 * n2)


def mejor_umbral(neg, pos):
    """Umbral que maximiza la exactitud balanceada. Devuelve (umbral, bal_acc,
    tasa_fp, tasa_fn)."""
    if len(neg) == 0 or len(pos) == 0:
        return None
    candidatos = np.unique(np.concatenate([neg, pos]))
    mejor = None
    for t in candidatos:
        tp = np.mean(pos >= t)
        fp = np.mean(neg >= t)
        bal = (tp + (1 - fp)) / 2.0
        if mejor is None or bal > mejor[1]:
            mejor = (float(t), float(bal), float(fp), float(1 - tp))
    return mejor


def analizar_regimen(filas, nombre_regimen, etiqueta_neg, etiqueta_pos, metrica="ratio_db"):
    print(f"\n--- Regimen: {nombre_regimen} ---")
    neg = np.array([f[metrica] for f in filas if f["label"] == etiqueta_neg])
    pos = np.array([f[metrica] for f in filas if f["label"] == etiqueta_pos])

    print(f"  {metrica}:")
    resumen(neg, f"{etiqueta_neg} (sin eating)")
    resumen(pos, f"{etiqueta_pos} (con eating)")

    if len(neg) == 0 or len(pos) == 0:
        print("  [aviso] falta una de las dos clases, no se puede evaluar separacion")
        return

    a = auc(neg, pos)
    print(f"\n  AUC = {a:.3f}   (0.5 = inutil, >0.9 = separacion fuerte)")
    m = mejor_umbral(neg, pos)
    if m:
        t, bal, fp, fn = m
        print(f"  Mejor umbral: {metrica} >= {t:.2f}  ->  exactitud balanceada {bal*100:.1f}%  "
              f"(falsos positivos {fp*100:.1f}%, falsos negativos {fn*100:.1f}%)")

    solape_lo, solape_hi = np.percentile(pos, 10), np.percentile(neg, 90)
    if solape_hi < solape_lo:
        print(f"  Sin solape entre p90 de '{etiqueta_neg}' ({solape_hi:.2f}) y "
              f"p10 de '{etiqueta_pos}' ({solape_lo:.2f}) -- separacion holgada.")
    else:
        print(f"  Zona de solape: p90 de '{etiqueta_neg}'={solape_hi:.2f} supera "
              f"p10 de '{etiqueta_pos}'={solape_lo:.2f} -- hay clips ambiguos.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                     help="maximo de clips por clase (para una corrida rapida de prueba)")
    ap.add_argument("--out-csv", default=None,
                     help="guarda las metricas por clip en un CSV para inspeccion posterior")
    ap.add_argument("--metric", default="ratio_db",
                     choices=["ratio_db", "pct_active", "prominence_db"],
                     help="metrica a calibrar. Default ratio_db: es la unica que funciona en "
                          "ambos regimenes segun sweep_intensity_features.py (AUC 0.869 OFF / "
                          "0.985 ON), y es invariante a la ganancia del hidrofono")
    ap.add_argument("--exclude-sessions", default=None,
                     help="fechas separadas por coma a excluir, ej. 05_06_2026,06_06_2026. "
                          "Sirve para probar si una sesion sospechosa esta contaminando la "
                          "calibracion, SIN mover ni borrar archivos")
    args = ap.parse_args()

    print(f"ROOT_DIR = {ROOT_DIR}")
    print(f"Metrica calibrada: {args.metric}")
    print(f"(pct_active usa piso + {INTENSITY_ACTIVE_DB:.0f} dB)\n")

    if args.exclude_sessions:
        print(f"Sesiones excluidas: {args.exclude_sessions}\n")
    filas = []
    for folder, etiqueta, _aire, _eat in CLASES:
        filas += medir_clase(folder, etiqueta, args.limit, args.exclude_sessions)

    if not filas:
        raise SystemExit("No se pudo medir ningun clip. Revisa ROOT_DIR y los nombres de clase en config.py")

    analizar_regimen(filas, "aireador OFF", "repose", "eating", args.metric)
    analizar_regimen(filas, "aireador ON", "repose_aireation", "eating_aireation", args.metric)

    print(f"\n--- Comparacion entre regimenes ({args.metric} por clase) ---")
    for etiqueta in ("repose", "eating", "repose_aireation", "eating_aireation"):
        vals = np.array([f[args.metric] for f in filas if f["label"] == etiqueta])
        resumen(vals, etiqueta)
    if args.metric == "ratio_db":
        print("  Con ratio_db lo esperable es el mismo patron de signo en AMBOS regimenes:")
        print("  negativo sin eating, positivo con eating. Si es asi, el corte vive cerca de")
        print("  0 dB y es interpretable ('domina la banda del click o la del fondo').")
    else:
        print("  Ojo: pct_active NO es comparable entre regimenes (sin aireador el piso es")
        print("  bajisimo y 'repose' limpio marca mas actividad que 'eating_aireation').")
        print("  Con esa metrica el umbral debe elegirse POR REGIMEN, nunca uno global.")

    if args.out_csv:
        campos = ["file", "label", "pct_active", "prominence_db", "ratio_db", "floor_db", "n_windows"]
        with open(args.out_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=campos)
            w.writeheader()
            for f in filas:
                w.writerow({k: f[k] for k in campos})
        print(f"\nMetricas por clip guardadas en {args.out_csv}")


if __name__ == "__main__":
    main()
