"""
Barrido empirico de metricas candidatas de intensidad, midiendo el poder de
separacion (AUC) de cada una POR REGIMEN de aireador.

Por que existe: la primera metrica del indice (pct_active con piso+10dB) resulto
excelente con aireador ON (AUC 0.985) pero inutil con aireador OFF (AUC 0.555,
apenas mejor que azar). Causa: sin aireador el piso de ruido esta al limite del
ambiente/sensor, asi que cualquier fluctuacion minima supera piso+10dB y la
medida relativa pierde sentido -- medido, 'repose' limpio marca 7.06% de media,
MAS que 'eating_aireation' (3.36%).

En vez de adivinar la siguiente metrica, este script calcula una bateria de
candidatas sobre los mismos clips y reporta cual separa mejor en cada regimen.
La eleccion final sale de estos numeros, no de intuicion.

Candidatas (todas baratas, numpy/scipy):
  pct_active_XX  densidad de ventanas activas a distintos margenes sobre el piso
                 (10/15/20/25 dB). Sube el margen para ver si en regimen
                 silencioso hace falta ser mas exigente.
  kurt_full      kurtosis del clip completo (log1p). Mide "que tan afilados" son
                 los picos; es invariante a ganancia, asi que no la afecta que
                 el hidrofono 44 grabe mas fuerte que el 38.
  kurt_band      kurtosis de la señal filtrada a la banda de clicks. Mas
                 focalizada que kurt_full: ignora lo que pase fuera de 3-10kHz.
  crest_band     factor de cresta en la banda de clicks (pico/RMS).
  prominence_db  cuanto superan al piso las ventanas activas (mediana).
  ratio_db       energia banda de clicks vs banda del aireador.
  rms_band_db    nivel absoluto en la banda de clicks. OJO: es sensible a la
                 ganancia del hidrofono, incluido aqui solo como referencia.

Uso (desde la raiz del repo):
    python data_pipeline/sweep_intensity_features.py --limit 300
    python data_pipeline/sweep_intensity_features.py --out-csv barrido.csv
"""
import os
import sys
import csv
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config/audio_io

import numpy as np
from scipy import signal
from scipy.stats import kurtosis as scipy_kurtosis

from config import (
    ROOT_DIR, CLASS_EATING, CLASS_REPOSE, CLASS_REPOSE_AIREATION,
    CLASS_EATING_AIREATION_REAL, CLICK_BAND_HZ, INTENSITY_WIN_S,
    INTENSITY_FLOOR_PERCENTILE, REFERENCE_BAND_HZ,
)
from audio_io import list_class_wavs, try_load_wav, sample_paths
from feeding_intensity import _bandpass
from validate_intensity_index import auc, mejor_umbral, CLASES

MARGENES_DB = [10, 15, 20, 25]


def features(x, sr):
    """Calcula todas las metricas candidatas de un clip en una sola pasada."""
    x = np.asarray(x, dtype=np.float64)
    x = x - np.mean(x)
    out = {}

    win = max(1, int(INTENSITY_WIN_S * sr))
    n_win = len(x) // win
    if n_win < 2:
        return None

    xb = _bandpass(x, sr, CLICK_BAND_HZ)
    env = np.sqrt(np.mean(xb[:n_win * win].reshape(n_win, win) ** 2, axis=1))
    env_db = 20 * np.log10(env + 1e-12)
    floor_db = float(np.percentile(env_db, INTENSITY_FLOOR_PERCENTILE))

    for m in MARGENES_DB:
        out[f"pct_active_{m}"] = 100.0 * float(np.mean(env_db > floor_db + m))

    activas = env_db[env_db > floor_db + 10]
    out["prominence_db"] = float(np.median(activas - floor_db)) if activas.size else 0.0

    out["kurt_full"] = float(np.log1p(max(scipy_kurtosis(x), 0.0)))
    out["kurt_band"] = float(np.log1p(max(scipy_kurtosis(xb), 0.0)))

    rms_b = float(np.sqrt(np.mean(xb ** 2)))
    out["crest_band"] = float(np.max(np.abs(xb)) / (rms_b + 1e-12))
    out["rms_band_db"] = 20 * np.log10(rms_b + 1e-12)

    nperseg = min(4096, len(x))
    f, pxx = signal.welch(x, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    click_p = float(np.sum(pxx[(f >= CLICK_BAND_HZ[0]) & (f < CLICK_BAND_HZ[1])]))
    aire_p = float(np.sum(pxx[(f >= REFERENCE_BAND_HZ[0]) & (f < REFERENCE_BAND_HZ[1])]))
    out["ratio_db"] = 10 * np.log10((click_p + 1e-20) / (aire_p + 1e-20))

    return out


def medir(folder, etiqueta, limit):
    paths = list_class_wavs(ROOT_DIR, folder)
    if limit:
        paths = sample_paths(paths, limit)
    total = len(paths)
    if total == 0:
        print(f"  [aviso] {folder}: 0 archivos")
        return []
    print(f"  midiendo {etiqueta} ({total} clips)...")
    step = max(1, total // 10)
    filas = []
    for i, p in enumerate(paths, start=1):
        x, sr = try_load_wav(p)
        if x is not None:
            f = features(x, sr)
            if f is not None:
                f["label"] = etiqueta
                f["file"] = p
                filas.append(f)
        if i % step == 0 or i == total:
            print(f"    [{i}/{total}] {100*i/total:.0f}%")
    return filas


def reportar(filas, regimen, etiqueta_neg, etiqueta_pos, nombres):
    print(f"\n--- Regimen: {regimen}  ({etiqueta_neg} vs {etiqueta_pos}) ---")
    neg_rows = [f for f in filas if f["label"] == etiqueta_neg]
    pos_rows = [f for f in filas if f["label"] == etiqueta_pos]
    if not neg_rows or not pos_rows:
        print("  [aviso] falta una de las dos clases")
        return

    resultados = []
    for n in nombres:
        neg = np.array([f[n] for f in neg_rows])
        pos = np.array([f[n] for f in pos_rows])
        a = auc(neg, pos)
        # si la metrica separa "al reves", |AUC-0.5| igual mide poder de separacion
        a_efectiva = max(a, 1 - a)
        invertida = a < 0.5
        # si separa invertida, se niegan AMBOS grupos manteniendo sus roles
        # (negar intercambiando roles seria un doble swap y daria bal.acc ~50%).
        m = mejor_umbral(neg, pos) if not invertida else mejor_umbral(-neg, -pos)
        bal = m[1] if m else float("nan")
        resultados.append((a_efectiva, a, invertida, n, bal, np.mean(neg), np.mean(pos)))

    resultados.sort(reverse=True)
    print(f"  {'metrica':16s} {'AUC':>7s} {'bal.acc':>8s} {'media neg':>10s} {'media pos':>10s}  nota")
    for a_ef, a, inv, n, bal, mn, mp in resultados:
        nota = "(separa invertida)" if inv else ""
        marca = "  <<<" if a_ef >= 0.90 else ""
        print(f"  {n:16s} {a_ef:7.3f} {bal*100:7.1f}% {mn:10.2f} {mp:10.2f}  {nota}{marca}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="maximo de clips por clase")
    ap.add_argument("--out-csv", default=None, help="guarda todas las metricas por clip")
    args = ap.parse_args()

    print(f"ROOT_DIR = {ROOT_DIR}\n")
    filas = []
    for folder, etiqueta, _a, _e in CLASES:
        filas += medir(folder, etiqueta, args.limit)

    if not filas:
        raise SystemExit("No se midio ningun clip. Revisa ROOT_DIR y los nombres de clase.")

    nombres = [k for k in filas[0] if k not in ("label", "file")]
    reportar(filas, "aireador OFF", "repose", "eating", nombres)
    reportar(filas, "aireador ON", "repose_aireation", "eating_aireation", nombres)

    print("\nLeer asi: AUC 0.5 = la metrica no distingue nada; >0.90 (marcado <<<) = separacion")
    print("fuerte. La metrica elegida para cada regimen deberia ser la de AUC mas alto ahi,")
    print("y no tiene por que ser la misma en ambos regimenes.")

    if args.out_csv:
        campos = ["file", "label"] + nombres
        with open(args.out_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=campos)
            w.writeheader()
            for f in filas:
                w.writerow({k: f.get(k) for k in campos})
        print(f"\nMetricas por clip guardadas en {args.out_csv}")


if __name__ == "__main__":
    main()
