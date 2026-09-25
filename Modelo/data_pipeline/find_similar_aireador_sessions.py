"""
Busca sesiones cuyo aireador se parezca al de una sesion de referencia
(por defecto 01_05_2026), SIN usar el modelo.

Se agrego en sept-2026: en test, repose_aireation 01_05_2026 (118 clips) sale
0% ON en la cabeza de aireador. Escuchando, el aireador esta pero vive en
~1500-6000 Hz (no en 700-4000 como el resto) y es debil (-97 dB, casi el
nivel del repose de ese dia). La idea es pasar el dia a train, pero antes hay
que saber si en train ya hay sesiones asi (entonces el problema no es de datos)
o en val/test (candidatas a mover, dejando alguna para medir).

No se usa el modelo porque en train ya memorizo sus sesiones.

Por sesion, solo con clips de repose_aireation (sin eating que contamine la
banda), calcula:
  - forma: dB de cada banda de BANDAS relativo a la energia total 700-8000 Hz.
    Invariante a ganancia: compara el timbre, no el volumen.
  - exceso: dB por banda de repose_aireation MENOS repose del mismo dia (si el
    dia tiene repose). Aisla lo que agrega el aireador sobre el fondo de ese
    dia/hidrofono; es la columna mas fiel a "donde esta el aireador".
  - nivel: dB absoluto en 700-8000 Hz.
  - dist: distancia euclidea de la forma (y del exceso, si hay) a la sesion de
    referencia. Ordena la tabla de mas a menos parecida.

Lee los splits para saber en que split esta cada sesion.

Uso (desde la raiz del repo):
    python data_pipeline/find_similar_aireador_sessions.py
    python data_pipeline/find_similar_aireador_sessions.py --ref 01_05_2026 --n 40
"""
import os
import sys
import csv
import argparse
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import numpy as np
from scipy import signal

from config import SPLITS_DIR, RANDOM_SEED
from audio_io import try_load_wav, sample_paths

SPLITS = ("train", "val", "test")
BANDAS = [(700, 1500), (1500, 3000), (3000, 4500), (4500, 6000), (6000, 8000)]
TOTAL = (700, 8000)


def espectro_bandas(path):
    """dB por banda de BANDAS y dB total en TOTAL, de un clip. None si no se lee."""
    x, sr = try_load_wav(path)
    if x is None:
        return None
    x = x - np.mean(x)
    f, pxx = signal.welch(x, fs=sr, nperseg=min(4096, len(x)))
    def db(lo, hi):
        return 10 * np.log10(float(np.sum(pxx[(f >= lo) & (f < hi)])) + 1e-20)
    return np.array([db(lo, hi) for lo, hi in BANDAS]), db(*TOTAL)


def media_sesion(paths, n):
    """Media (en potencia, no en dB) de las bandas sobre una muestra de la sesion."""
    bandas, totales = [], []
    for p in sample_paths(paths, n, seed=RANDOM_SEED):
        r = espectro_bandas(p)
        if r is not None:
            bandas.append(10 ** (r[0] / 10))
            totales.append(10 ** (r[1] / 10))
    if not bandas:
        return None
    return 10 * np.log10(np.mean(bandas, axis=0)), 10 * np.log10(np.mean(totales)), len(bandas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="01_05_2026", help="sesion de referencia (default 01_05_2026)")
    ap.add_argument("--n", type=int, default=40, help="clips por sesion y clase (default 40)")
    args = ap.parse_args()

    # (sesion, label) -> rutas, y sesion -> splits donde aparece
    rutas = defaultdict(list)
    split_de = defaultdict(set)
    for s in SPLITS:
        with open(os.path.join(SPLITS_DIR, f"{s}.csv"), newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r.get("source", "real") != "real":
                    continue
                if r["label"] in ("repose_aireation", "repose"):
                    rutas[(r["session"], r["label"])].append(r["file"])
                    split_de[r["session"]].add(s)

    sesiones = sorted({ses for ses, lab in rutas if lab == "repose_aireation"})
    if args.ref not in sesiones:
        raise SystemExit(f"{args.ref} no tiene clips de repose_aireation en los splits.")

    print(f"Midiendo {len(sesiones)} sesiones de repose_aireation (hasta {args.n} clips por sesion y clase)...")
    filas = {}
    for ses in sesiones:
        on = media_sesion(rutas[(ses, "repose_aireation")], args.n)
        if on is None:
            continue
        bandas_on, total_on, n_on = on
        off = media_sesion(rutas[(ses, "repose")], args.n) if (ses, "repose") in rutas else None
        exceso = (bandas_on - off[0]) if off is not None else None
        filas[ses] = dict(forma=bandas_on - total_on, exceso=exceso, nivel=total_on, n=n_on,
                          split="/".join(sorted(split_de[ses])))

    ref = filas[args.ref]
    for ses, f in filas.items():
        f["dist_forma"] = float(np.linalg.norm(f["forma"] - ref["forma"]))
        f["dist_exceso"] = (float(np.linalg.norm(f["exceso"] - ref["exceso"]))
                            if f["exceso"] is not None and ref["exceso"] is not None else None)

    nombres = [f"{lo/1000:g}-{hi/1000:g}k" for lo, hi in BANDAS]
    print(f"\nReferencia: {args.ref} ({ref['split']})")
    print("forma = dB de cada banda relativo al total 700-8000 Hz (timbre, sin volumen)")
    print("exceso = dB repose_aireation - repose del mismo dia (lo que agrega el aireador); '-' si no hay repose ese dia\n")
    cab = f"  {'sesion':11s} {'split':>10s} {'n':>3s} {'nivel dB':>8s} {'d.forma':>7s} {'d.exceso':>8s}"
    cab += "  forma[" + " ".join(f"{b:>8s}" for b in nombres) + "]"
    cab += "  exceso[" + " ".join(f"{b:>8s}" for b in nombres) + "]"
    print(cab)
    orden = sorted(filas, key=lambda s: (filas[s]["dist_exceso"] if filas[s]["dist_exceso"] is not None
                                         else filas[s]["dist_forma"] + 100, filas[s]["dist_forma"]))
    for ses in orden:
        f = filas[ses]
        de = f"{f['dist_exceso']:8.1f}" if f["dist_exceso"] is not None else f"{'-':>8s}"
        linea = f"  {ses:11s} {f['split']:>10s} {f['n']:3d} {f['nivel']:8.1f} {f['dist_forma']:7.1f} {de}"
        linea += "  forma[" + " ".join(f"{v:8.1f}" for v in f["forma"]) + "]"
        if f["exceso"] is not None:
            linea += "  exceso[" + " ".join(f"{v:8.1f}" for v in f["exceso"]) + "]"
        else:
            linea += "  exceso[" + " ".join(f"{'-':>8s}" for _ in BANDAS) + "]"
        if ses == args.ref:
            linea += "  <-- referencia"
        print(linea)

    print("\nOrden: primero por d.exceso (sesiones con repose ese dia), despues las que solo tienen d.forma.")
    print("Si las sesiones mas cercanas estan en train, el modelo ya vio ese aireador y mover")
    print(f"{args.ref} ayuda poco; si estan en val/test, son candidatas a mover junto con {args.ref}.")


if __name__ == "__main__":
    main()
