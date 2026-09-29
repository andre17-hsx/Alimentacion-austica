"""
Desglosa el falso positivo critico (repose_aireation clasificado como eating)
POR SESION, usando el modelo YA ENTRENADO. Se agrego porque threshold_sweep.py
mostro que val.csv y test.csv NO estan de acuerdo -- a umbral 0.5, val da 7.2%
de FP critico contra 0.4% en test, y val necesita subir el umbral hasta ~0.85
para llegar a 0%, mucho mas que test (~0.70-0.75).

Los splits son por SESION completa (split_dataset.py), y val.csv tiene solo
180 clips de repose_aireation contra 474 en test -- unas pocas sesiones
dificiles pesan proporcionalmente mucho mas ahi. Antes de mover el umbral
global (que expondria al lazo real al mismo riesgo que arrastra val), hay que
saber si el problema esta concentrado en una sesion puntual (arreglable /
explicable, ej. ruido de fondo particular ese dia) o repartido parejo
(sistemico, mas preocupante).

Uso (desde la raiz del repo):
    python model/diagnose_fp_by_session.py
    python model/diagnose_fp_by_session.py --umbral 0.5
    python model/diagnose_fp_by_session.py --listar 5 --sesiones 12_06_2026,05_06_2026,22_05_2026,29_04_2026
    python model/diagnose_fp_by_session.py --real eating --pred repose --listar 5
    python model/diagnose_fp_by_session.py --model trained_model/best_model_corrida8.keras
"""
import os
import sys
import argparse
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config/audio_io

import numpy as np
import tensorflow as tf

from config import MODEL_OUT_DIR, SPLITS_DIR
from dataset import build_dataset
from audio_io import session_key_from_path


def diagnosticar(csv_path, model, umbral, listar=0, solo=frozenset(), real="repose_aireation", pred="eating"):
    """Errores `real` -> `pred` de la cabeza de eating, por sesion. Por defecto
    el FP critico (repose_aireation dicho eating). Con pred="repose" cuenta el
    caso inverso: clips de `real` con p_eating < umbral (eating perdido)."""
    print(f"\n=== {os.path.basename(csv_path)} ===")
    ds, rows = build_dataset(csv_path, shuffle=False, weighted=False)
    labels = [r["label"] for r in rows]
    preds = model.predict(ds, verbose=0)
    p_eating = preds["eating"].reshape(-1)
    p_aire = preds["aireador"].reshape(-1)

    def es_error(i):
        return p_eating[i] >= umbral if pred == "eating" else p_eating[i] < umbral

    mask = np.array([l == real for l in labels])
    if mask.sum() == 0:
        print(f"  [aviso] no hay clips de {real} en este split")
        return

    idx = np.where(mask)[0]
    por_sesion = defaultdict(lambda: {"n": 0, "fp": 0, "probs": []})
    for i in idx:
        s = session_key_from_path(rows[i]["file"])
        por_sesion[s]["n"] += 1
        por_sesion[s]["probs"].append(float(p_eating[i]))
        if es_error(i):
            por_sesion[s]["fp"] += 1

    filas = []
    for s, d in por_sesion.items():
        tasa = 100 * d["fp"] / d["n"]
        prob_media = float(np.mean(d["probs"]))
        prob_max = float(np.max(d["probs"]))
        filas.append((s, d["n"], d["fp"], tasa, prob_media, prob_max))
    filas.sort(key=lambda r: -r[3])

    n_total = mask.sum()
    fp_total = sum(d["fp"] for d in por_sesion.values())
    print(f"  {real} -> {pred}, umbral={umbral}  errores: {fp_total}/{n_total} ({100*fp_total/n_total:.1f}%)\n")
    print(f"  {'sesion':>12s}  {'n':>4s}  {'err':>4s}  {'% err':>7s}  {'p_eat media':>11s}  {'p_eat max':>9s}")
    for s, n, fp, tasa, pmed, pmax in filas:
        marca = "  <-- concentra los errores" if fp > 0 and tasa > 20 else ""
        print(f"  {s:>12s}  {n:4d}  {fp:4d}  {tasa:6.1f}%  {pmed:11.3f}  {pmax:9.3f}{marca}")

    if listar:
        # Los errores mas seguros de cada sesion, para escucharlos en Audacity:
        # con pred=eating, mayor p_eating primero; con pred=repose, menor primero.
        # p_aire dice si ademas el modelo oyo el aireador.
        fps = defaultdict(list)
        for i in idx:
            s = session_key_from_path(rows[i]["file"])
            if es_error(i) and (not solo or s in solo):
                fps[s].append(i)
        signo = -1 if pred == "eating" else 1
        print(f"\n  Top {listar} errores por sesion (los mas seguros primero):")
        for s, _, fp, _, _, _ in filas:
            if s not in fps:
                continue
            print(f"\n  {s}  ({fp} errores)")
            for i in sorted(fps[s], key=lambda i: signo * p_eating[i])[:listar]:
                print(f"    p_eating={p_eating[i]:.3f}  p_aire={p_aire[i]:.3f}  {rows[i]['file']}")


def resolver_modelo(nombre):
    if nombre in ("best", "final"):
        return os.path.join(MODEL_OUT_DIR, f"{nombre}_model.keras")
    return nombre


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--umbral", type=float, default=0.5)
    ap.add_argument("--model", default="best", help="best | final | ruta a un .keras")
    ap.add_argument("--real", default="repose_aireation",
                    choices=("repose_aireation", "repose", "eating", "eating_aireation"),
                    help="clase real a desglosar (default repose_aireation: el FP critico)")
    ap.add_argument("--pred", default="eating", choices=("eating", "repose"),
                    help="eating = p_eating >= umbral (default); repose = p_eating < umbral")
    ap.add_argument("--listar", type=int, default=0, metavar="N",
                    help="imprime los N errores mas seguros de cada sesion, con su ruta, para escucharlos")
    ap.add_argument("--sesiones", default="",
                    help="con --listar, solo estas sesiones separadas por coma (ej. 12_06_2026,22_05_2026)")
    args = ap.parse_args()
    solo = frozenset(s.strip() for s in args.sesiones.split(",") if s.strip())

    model_path = resolver_modelo(args.model)
    if not os.path.exists(model_path):
        raise SystemExit(f"No existe {model_path}. Corre train.py primero.")
    print(f"Cargando modelo desde {model_path}...")
    model = tf.keras.models.load_model(model_path)

    for split in ("val", "test"):
        csv_path = os.path.join(SPLITS_DIR, f"{split}.csv")
        if os.path.exists(csv_path):
            diagnosticar(csv_path, model, args.umbral, args.listar, solo, args.real, args.pred)
        else:
            print(f"[aviso] no existe {csv_path}, se omite")

    print("\nSi los errores se concentran en 1-2 sesiones (marcadas arriba), el problema")
    print("es puntual a esas sesiones, no un umbral mal elegido -- vale la pena escuchar algunos")
    print("clips de esa sesion para entender que las hace distintas (ruido de fondo, hidrofono,")
    print("volumen del aireador ese dia, etiqueta, etc).")


if __name__ == "__main__":
    main()
