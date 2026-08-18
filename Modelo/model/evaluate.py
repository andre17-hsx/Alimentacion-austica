"""
Evalua el modelo entrenado sobre val.csv y test.csv, con foco especial en el
chequeo que motivo todo este pipeline: la tasa de falsos positivos de "eating"
durante repose_aireation (el error que causo la sobrealimentacion).

Uso (desde la raiz del repo): python model/evaluate.py
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config

import numpy as np
import tensorflow as tf

from config import MODEL_OUT_DIR, SPLITS_DIR
from dataset import build_dataset, LABEL_TO_BINARY


def evaluate(csv_path, model):
    print(f"\nEvaluando {os.path.basename(csv_path)}...")
    # importante: usar las `rows` que devuelve build_dataset (ya filtradas de
    # corruptos, mismo orden que el dataset), NO releer el CSV original --
    # si no, el conteo de labels no coincide con el de predicciones cuando
    # se salto algun archivo corrupto.
    ds, rows = build_dataset(csv_path, shuffle=False, weighted=False)
    n = len(rows)
    print(f"  {n} clips cargados, corriendo predicciones...")
    labels = [r["label"] for r in rows]

    y_true_aireador = np.array([LABEL_TO_BINARY[l][0] for l in labels])
    y_true_eating = np.array([LABEL_TO_BINARY[l][1] for l in labels])

    preds = model.predict(ds, verbose=1)
    pred_aireador = (preds["aireador"].reshape(-1) >= 0.5).astype(int)
    pred_eating = (preds["eating"].reshape(-1) >= 0.5).astype(int)

    print(f"\n=== {os.path.basename(csv_path)} ({n} clips) ===")
    print(f"Accuracy aireador: {(pred_aireador == y_true_aireador).mean()*100:.1f}%")
    print(f"Accuracy eating:   {(pred_eating == y_true_eating).mean()*100:.1f}%")

    mask_repose_aireation = np.array([l == "repose_aireation" for l in labels])
    if mask_repose_aireation.sum() > 0:
        fp_rate = pred_eating[mask_repose_aireation].mean()
        n_fp = int(pred_eating[mask_repose_aireation].sum())
        print(f"\n[CRITICO] Falsos positivos de 'eating' durante repose_aireation: "
              f"{fp_rate*100:.1f}% ({n_fp}/{mask_repose_aireation.sum()})")
        print("            este es el error que causo la sobrealimentacion; debe estar cerca de 0%")
    else:
        print("\n[aviso] no hay clips de repose_aireation en este split; no se puede medir el chequeo critico")

    print("\nDesglose por clase real:")
    for lbl in sorted(set(labels)):
        m = np.array([l == lbl for l in labels])
        print(f"  {lbl:20s} n={m.sum():4d}  pred_aireador_on={pred_aireador[m].mean()*100:5.1f}%  "
              f"pred_eating_on={pred_eating[m].mean()*100:5.1f}%")


def main():
    model_path = os.path.join(MODEL_OUT_DIR, "best_model.keras")
    if not os.path.exists(model_path):
        raise SystemExit(f"No existe {model_path}. Corre train.py primero.")
    print(f"Cargando modelo desde {model_path}...")
    model = tf.keras.models.load_model(model_path)
    print("Modelo cargado.")

    any_evaluated = False
    for split in ("val", "test"):
        csv_path = os.path.join(SPLITS_DIR, f"{split}.csv")
        if os.path.exists(csv_path):
            evaluate(csv_path, model)
            any_evaluated = True
        else:
            print(f"[aviso] no existe {csv_path}, se omite")

    if not any_evaluated:
        print("No hay val.csv ni test.csv para evaluar. Corre split_dataset.py primero.")


if __name__ == "__main__":
    main()
