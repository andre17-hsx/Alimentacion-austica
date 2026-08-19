"""
Barre distintos umbrales de decision para la cabeza "eating" (en vez del 0.5
fijo que usa evaluate.py) y muestra el tradeoff entre la tasa critica de
falsos positivos (eating durante repose_aireation) y el recall de eating real
(clips etiquetados eating o eating_aireation) -- para elegir un umbral mejor
calibrado sin tocar los datos ni reentrenar.

No modifica nada: es solo diagnostico para decidir que umbral usar.

Uso (desde la raiz del repo):
    python model/threshold_sweep.py               # test.csv
    python model/threshold_sweep.py --split val    # val.csv
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config

import numpy as np
import tensorflow as tf

from config import MODEL_OUT_DIR, SPLITS_DIR, TF_MAX_CPU_THREADS

if TF_MAX_CPU_THREADS:
    tf.config.threading.set_intra_op_parallelism_threads(TF_MAX_CPU_THREADS)
    tf.config.threading.set_inter_op_parallelism_threads(max(1, TF_MAX_CPU_THREADS // 2))

from dataset import build_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--thresholds", default="0.5,0.6,0.7,0.75,0.8,0.85,0.9,0.95",
                     help="lista de umbrales separados por coma")
    args = ap.parse_args()
    thresholds = [float(t) for t in args.thresholds.split(",")]

    model_path = os.path.join(MODEL_OUT_DIR, "best_model.keras")
    if not os.path.exists(model_path):
        raise SystemExit(f"No existe {model_path}. Corre train.py primero.")
    print(f"Cargando modelo desde {model_path}...")
    model = tf.keras.models.load_model(model_path)

    csv_path = os.path.join(SPLITS_DIR, f"{args.split}.csv")
    if not os.path.exists(csv_path):
        raise SystemExit(f"No existe {csv_path}. Corre split_dataset.py primero.")

    ds, rows = build_dataset(csv_path, shuffle=False, weighted=False)
    labels = [r["label"] for r in rows]
    print(f"Corriendo predicciones sobre {len(rows)} clips de {args.split}.csv...")
    preds = model.predict(ds, verbose=1)
    prob_eating = preds["eating"].reshape(-1)

    is_repose_aireation = np.array([l == "repose_aireation" for l in labels])
    is_real_eating = np.array([l in ("eating", "eating_aireation") for l in labels])
    is_eating_aireation = np.array([l == "eating_aireation" for l in labels])

    n_ra = is_repose_aireation.sum()
    n_eat = is_real_eating.sum()
    n_ea = is_eating_aireation.sum()

    print(f"\n{'umbral':>7s} {'FP repose_aireation':>20s} {'recall eating (todo)':>21s} "
          f"{'recall eating_aireation':>24s}")
    for thr in thresholds:
        pred = prob_eating >= thr
        fp_rate = 100 * pred[is_repose_aireation].mean() if n_ra else float("nan")
        recall = 100 * pred[is_real_eating].mean() if n_eat else float("nan")
        recall_ea = 100 * pred[is_eating_aireation].mean() if n_ea else float("nan")
        marker = "  <- actual (default)" if thr == 0.5 else ""
        print(f"{thr:7.2f} {fp_rate:19.1f}% {recall:20.1f}% {recall_ea:23.1f}%{marker}")

    print(f"\n(n={n_ra} repose_aireation, n={n_eat} eating real total, n={n_ea} eating_aireation real)")
    print("\nBusca el umbral mas alto donde 'FP repose_aireation' ya baje a un nivel aceptable")
    print("sin que 'recall eating_aireation' caiga demasiado -- ese es tu mejor punto de operacion.")


if __name__ == "__main__":
    main()
