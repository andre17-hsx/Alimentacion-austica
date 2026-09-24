"""
Desglosa la cabeza de AIREADOR por sesion y clase: en que dias el modelo dice
aireador ON cuando la etiqueta dice OFF (y al reves).

Se agrego en la corrida 7 (sept-2026). En todas las corridas con splits por
sesion, desde la epoca 2 la cabeza de aireador "colapsa" en val: recall ~1.0
con precision ~.6, es decir dice ON en ~30% de los clips etiquetados sin
aireador. Siempre se leyo como error del modelo. Pero aireador_detector.py
(sin ML, energia en 700-4000 Hz) marca 92-100% ON en ~15 sesiones VIEJAS de
ultramix_eating (feb, may, jun), entre ellas 23_05 que esta en val. Si esos
dias tienen aireador de verdad, el modelo que "colapsa" lo esta oyendo y es la
etiqueta la que falla -- lo mismo que paso con eating antes de reetiquetar.

Este script lo decide sin escuchar: si los ON de clases OFF se concentran en
los mismos dias que el detector marca ON, es etiqueta; si estan repartidos,
es el modelo. Con --energia agrega, por sesion, la energia en banda del
detector (muestra hasta 40 clips por sesion) para cruzarlas en la misma tabla.

Uso (desde la raiz del repo):
    python model/diagnose_aireador_by_session.py
    python model/diagnose_aireador_by_session.py --model final --energia
    python model/diagnose_aireador_by_session.py --model trained_model/best_model_corrida5.keras
"""
import os
import sys
import argparse
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_pipeline"))

import numpy as np
import tensorflow as tf

from config import MODEL_OUT_DIR, SPLITS_DIR, RANDOM_SEED
from dataset import build_dataset
from audio_io import session_key_from_path, sample_paths

ON_LABELS = {"repose_aireation", "eating_aireation"}


def resolver_modelo(nombre):
    if nombre in ("best", "final"):
        return os.path.join(MODEL_OUT_DIR, f"{nombre}_model.keras")
    if nombre == "best_aireador":
        return os.path.join(MODEL_OUT_DIR, "best_aireador.keras")
    return nombre


def diagnosticar(csv_path, model, umbral, energia, umbral_db, n_energia):
    print(f"\n=== {os.path.basename(csv_path)} ===")
    ds, rows = build_dataset(csv_path, shuffle=False, weighted=False)
    p_aire = model.predict(ds, verbose=0)["aireador"].reshape(-1)

    grupos = defaultdict(list)  # (label, sesion) -> indices
    for i, r in enumerate(rows):
        grupos[(r["label"], session_key_from_path(r["file"]))].append(i)

    if energia:
        from aireador_detector import clip_mean_band_energy_db

    filas = []
    for (label, ses), idx in grupos.items():
        probs = p_aire[idx]
        pct_on = 100.0 * float((probs >= umbral).mean())
        esperado_on = label in ON_LABELS
        # "raro" = el modelo contradice la etiqueta en mas de 1 de cada 5 clips
        raro = (pct_on < 80) if esperado_on else (pct_on > 20)
        e_media, e_pct = None, None
        if energia:
            paths = sample_paths([rows[i]["file"] for i in idx], n_energia, seed=RANDOM_SEED)
            vals = np.array([clip_mean_band_energy_db(p) for p in paths])
            e_media, e_pct = float(vals.mean()), 100.0 * float((vals >= umbral_db).mean())
        filas.append((label, ses, len(idx), pct_on, float(probs.mean()), e_media, e_pct, esperado_on, raro))

    # primero lo que contradice a la etiqueta, y dentro de eso lo mas grande
    filas.sort(key=lambda f: (f[0], not f[8], -f[2]))
    cab = f"  {'clase':17s} {'sesion':11s} {'n':>4s} {'% ON modelo':>11s} {'prob media':>10s}"
    if energia:
        cab += f" {'dB detector':>11s} {'% ON detector':>13s}"
    print(cab + "  esperado")
    for label, ses, n, pct_on, pmed, e_media, e_pct, esperado_on, raro in filas:
        linea = f"  {label:17s} {ses:11s} {n:4d} {pct_on:10.1f}% {pmed:10.3f}"
        if energia:
            linea += f" {e_media:11.1f} {e_pct:12.0f}%"
        linea += f"  {'ON' if esperado_on else 'OFF'}"
        if raro:
            coincide = ""
            if energia:
                det_on = e_pct >= 50
                mod_on = pct_on >= 50
                coincide = ("  (el detector coincide con el modelo -> sospechar etiqueta)"
                            if det_on == mod_on else "  (el detector coincide con la etiqueta -> error del modelo)")
            linea += f"  <-- contradice la etiqueta{coincide}"
        print(linea)

    off = [i for i, r in enumerate(rows) if r["label"] not in ON_LABELS]
    if off:
        n_on = int((p_aire[off] >= umbral).sum())
        print(f"\n  clips etiquetados SIN aireador que el modelo dice ON: {n_on}/{len(off)} ({100 * n_on / len(off):.1f}%)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="best", help="best | final | best_aireador | ruta a un .keras")
    ap.add_argument("--umbral", type=float, default=0.5)
    ap.add_argument("--energia", action="store_true",
                    help="agrega la energia en banda del detector por sesion (lee audio, tarda unos minutos)")
    ap.add_argument("--umbral-db", type=float, default=-93.5,
                    help="umbral del detector en dB (default: calibracion del 24/09/2026 con --limit 400)")
    ap.add_argument("--n-energia", type=int, default=40, help="clips por sesion para la energia (default 40)")
    args = ap.parse_args()

    model_path = resolver_modelo(args.model)
    if not os.path.exists(model_path):
        raise SystemExit(f"No existe {model_path}.")
    print(f"Cargando modelo desde {model_path}...")
    model = tf.keras.models.load_model(model_path)

    for split in ("val", "test"):
        csv_path = os.path.join(SPLITS_DIR, f"{split}.csv")
        if os.path.exists(csv_path):
            diagnosticar(csv_path, model, args.umbral, args.energia, args.umbral_db, args.n_energia)

    print("\nSi los ON en clases OFF se concentran en pocos dias y el detector los marca ON,")
    print("es etiqueta (aireador presente y no anotado): escuchar esos dias antes de otra corrida.")


if __name__ == "__main__":
    main()
