"""
Barre el umbral de decision de la cabeza 'eating' sobre el modelo YA
ENTRENADO, sin reentrenar nada -- la palanca mas barata para recuperar recall
de eating sin perder lo que se gano en falsos positivos.

Por que existe: evaluate.py usa 0.5 fijo como umbral (pred_eating = prob >=
0.5). Pero el modelo da una probabilidad continua; el umbral de decision es
una eleccion posterior al entrenamiento, no parte de el. Si muchos de los
eating->repose (falsos negativos) tienen probabilidad cerca del borde (ej.
0.3-0.5) mientras los falsos positivos reales estan lejos del borde (cerca de
0), bajar el umbral recupera recall casi gratis. Si los FP tambien estan cerca
del borde, bajarlo los va a subir junto con el recall -- eso es exactamente lo
que esta tabla deja ver ANTES de decidir.

El umbral de 'aireador' se deja fijo en 0.5 (esa cabeza ya anda muy bien,
99%+, no hace falta tocarla).

Uso (desde la raiz del repo):
    python model/threshold_sweep.py
    python model/threshold_sweep.py --min 0.1 --max 0.9 --step 0.05
    python model/threshold_sweep.py --model trained_model/best_model_corrida9.keras
"""
import os
import sys
import argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import numpy as np
import tensorflow as tf

from config import MODEL_OUT_DIR, SPLITS_DIR
from dataset import build_dataset, LABEL_TO_BINARY


def cargar_probs(csv_path, model):
    ds, rows = build_dataset(csv_path, shuffle=False, weighted=False)
    labels = [r["label"] for r in rows]
    preds = model.predict(ds, verbose=0)
    p_eating = preds["eating"].reshape(-1)
    return labels, p_eating


def barrer(labels, p_eating, umbrales):
    labels = np.array(labels)
    es_repose_aireation = labels == "repose_aireation"
    es_repose = labels == "repose"
    es_eating_real = (labels == "eating") | (labels == "eating_aireation")

    n_ra = es_repose_aireation.sum()
    n_r = es_repose.sum()
    n_e = es_eating_real.sum()

    print(f"{'umbral':>7s}  {'FP repose_aireation':>20s}  {'FP repose':>12s}  {'deteccion eating':>17s}")
    filas = []
    for u in umbrales:
        pred = p_eating >= u
        fp_ra = pred[es_repose_aireation].mean() if n_ra else float("nan")
        fp_r = pred[es_repose].mean() if n_r else float("nan")
        det = pred[es_eating_real].mean() if n_e else float("nan")
        marca = "  <- default" if abs(u - 0.5) < 1e-9 else ""
        print(f"{u:7.2f}  {fp_ra*100:18.1f}%  {fp_r*100:10.1f}%  {det*100:15.1f}%{marca}")
        filas.append((u, fp_ra, fp_r, det))
    return filas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min", type=float, default=0.05)
    ap.add_argument("--max", type=float, default=0.95)
    ap.add_argument("--step", type=float, default=0.05)
    ap.add_argument("--model", default="best", help="best | final | ruta a un .keras")
    args = ap.parse_args()

    model_path = (os.path.join(MODEL_OUT_DIR, f"{args.model}_model.keras")
                  if args.model in ("best", "final") else args.model)
    if not os.path.exists(model_path):
        raise SystemExit(f"No existe {model_path}. Corre train.py primero.")
    print(f"Cargando modelo desde {model_path}...")
    model = tf.keras.models.load_model(model_path)

    umbrales = np.arange(args.min, args.max + 1e-9, args.step)

    for split in ("val", "test"):
        csv_path = os.path.join(SPLITS_DIR, f"{split}.csv")
        if not os.path.exists(csv_path):
            print(f"[aviso] no existe {csv_path}, se omite")
            continue
        print(f"\n=== {split}.csv ===")
        labels, p_eating = cargar_probs(csv_path, model)
        barrer(labels, p_eating, umbrales)

    print("\nComo leerlo: 'FP repose_aireation' es el error critico (causo la sobrealimentacion),")
    print("debe quedar cerca de 0% en TODO el rango que consideres. 'deteccion eating' es cuanto")
    print("eating real capturarias con ese umbral. Busca el umbral MAS BAJO donde el FP critico")
    print("todavia se mantenga aceptable -- ese te da el mayor recall posible sin ceder en lo que")
    print("importa. Compara val y test: si el umbral que funciona bien en uno se rompe en el otro,")
    print("no es un punto de operacion confiable, es ruido de esa sesion en particular.")


if __name__ == "__main__":
    main()
