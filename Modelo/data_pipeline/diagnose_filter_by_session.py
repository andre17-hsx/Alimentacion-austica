"""
Diagnostico: el filtro de intensidad (filter_eating_by_intensity.py) rechazo
90% de la clase eating (456 pasan de 4813). Antes de tocar nada del dataset,
hay que saber SI ese rechazo esta concentrado en ciertas sesiones/fechas (lo
que confirmaria que la escala de intensidad, calibrada con UNA sola sesion, no
generaliza) o si esta repartido parejo (lo que apuntaria a otra causa).

Este script agrupa por sesion (fecha, misma convencion que split_dataset.py) y
reporta la tasa de aprobacion de cada una, junto con el RMS medio de la sesion
(para ver si las sesiones que fallan tambien graban a un nivel distinto -- ya
confirmado en 4 clips de ejemplo del 06/05/2026: ~15dB mas fuerte que la sesion
de referencia del 03/08/2026 usada para calibrar las anclas).

Uso (desde la raiz del repo):
    python data_pipeline/diagnose_filter_by_session.py
    python data_pipeline/diagnose_filter_by_session.py --regimen off
    python data_pipeline/diagnose_filter_by_session.py --regimen on
"""
import os
import sys
import argparse
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import numpy as np

from config import ROOT_DIR, CLASS_EATING, CLASS_EATING_AIREATION_REAL, INTENSITY_RELAUNCH_PCT
from audio_io import list_class_wavs, try_load_wav, is_baby_shrimp, session_key_from_path
from feeding_intensity import intensity_from_array, intensidad_pct


def analizar(clase, aire, nombre_regimen):
    print(f"\n{'='*70}\n{clase} ({nombre_regimen})\n{'='*70}")
    todos = list_class_wavs(ROOT_DIR, clase)
    candidatos = [p for p in todos if not is_baby_shrimp(p)]
    print(f"{len(candidatos)} clips (excluyendo baby_shrimp)\n")

    por_sesion = defaultdict(lambda: {"pasan": 0, "fallan": 0, "rms": []})
    step = max(1, len(candidatos) // 20)
    for i, p in enumerate(candidatos, start=1):
        x, sr = try_load_wav(p)
        if x is not None:
            m = intensity_from_array(x, sr)
            pct = intensidad_pct(m, aireador_on=aire)
            rms_db = float(20 * np.log10(np.sqrt(np.mean(x**2)) + 1e-12))
            s = session_key_from_path(p)
            if pct >= INTENSITY_RELAUNCH_PCT:
                por_sesion[s]["pasan"] += 1
            else:
                por_sesion[s]["fallan"] += 1
            por_sesion[s]["rms"].append(rms_db)
        if i % step == 0 or i == len(candidatos):
            print(f"  [{i}/{len(candidatos)}] {100*i/len(candidatos):.0f}%", end="\r")
    print()

    filas = []
    for s, d in por_sesion.items():
        total = d["pasan"] + d["fallan"]
        tasa = 100 * d["pasan"] / total if total else 0
        rms_medio = float(np.mean(d["rms"])) if d["rms"] else float("nan")
        filas.append((s, total, tasa, rms_medio))
    filas.sort(key=lambda r: r[2])  # peor tasa primero

    print(f"\n{'sesion':>12s}  {'n':>5s}  {'% pasa':>7s}  {'RMS medio':>10s}")
    for s, total, tasa, rms in filas:
        print(f"  {s:>10s}  {total:5d}  {tasa:6.1f}%  {rms:9.1f}dB")

    tasas = [f[2] for f in filas]
    rms_vals = [f[3] for f in filas]
    if len(filas) >= 3:
        rho = float(np.corrcoef(rms_vals, tasas)[0, 1])
        print(f"\nCorrelacion entre RMS medio de la sesion y % que pasa el filtro: {rho:+.2f}")
        print("(si es fuertemente positiva: las sesiones mas fuertes/ruidosas pasan mas --")
        print(" apunta a que el filtro depende del nivel de grabacion, no solo de si hay eating)")
    print(f"\nSesiones distintas: {len(filas)}   "
          f"tasa de aprobacion global: {100*sum(f[1]*f[2]/100 for f in filas)/max(1,sum(f[1] for f in filas)):.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regimen", choices=["off", "on", "ambos"], default="ambos")
    args = ap.parse_args()
    if args.regimen in ("off", "ambos"):
        analizar(CLASS_EATING, False, "aireador OFF")
    if args.regimen in ("on", "ambos"):
        analizar(CLASS_EATING_AIREATION_REAL, True, "aireador ON")


if __name__ == "__main__":
    main()
