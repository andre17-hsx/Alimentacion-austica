"""
Evalua el modelo entrenado sobre val.csv y test.csv, con foco especial en el
chequeo que motivo todo este pipeline: la tasa de falsos positivos de "eating"
durante repose_aireation (el error que causo la sobrealimentacion).

Uso (desde la raiz del repo):
    python model/evaluate.py
    python model/evaluate.py --model trained_model/best_model_corrida9.keras --umbral-eating 0.85
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config

import numpy as np
import tensorflow as tf

from config import MODEL_OUT_DIR, SPLITS_DIR
from dataset import build_dataset, LABEL_TO_BINARY
from temporal_metrics import reportar as reportar_temporal

CLASS_ORDER = ["repose", "repose_aireation", "eating", "eating_aireation"]
BINARY_TO_LABEL = {v: k for k, v in LABEL_TO_BINARY.items()}  # (aireador, eating) -> label


def print_confusion_matrix(labels, pred_aireador, pred_eating):
    """Matriz de confusion 4x4 (repose/repose_aireation/eating/eating_aireation)
    derivada de combinar las 2 cabezas binarias. Filas = clase real, columnas =
    prediccion del modelo."""
    pred_labels = [BINARY_TO_LABEL[(int(a), int(e))] for a, e in zip(pred_aireador, pred_eating)]

    counts = {t: {p: 0 for p in CLASS_ORDER} for t in CLASS_ORDER}
    for true_l, pred_l in zip(labels, pred_labels):
        counts[true_l][pred_l] += 1

    col_w = 18
    print("\nMatriz de confusion (filas=real, columnas=prediccion):")
    print(" " * col_w + "".join(f"{p:>{col_w}s}" for p in CLASS_ORDER) + f"{'total':>{col_w}s}")
    for t in CLASS_ORDER:
        row_total = sum(counts[t].values())
        if row_total == 0:
            continue
        row_str = f"{t:<{col_w}s}" + "".join(f"{counts[t][p]:>{col_w}d}" for p in CLASS_ORDER)
        print(row_str + f"{row_total:>{col_w}d}")

    print("\nMatriz de confusion normalizada por fila (% del total real de esa clase):")
    print(" " * col_w + "".join(f"{p:>{col_w}s}" for p in CLASS_ORDER))
    for t in CLASS_ORDER:
        row_total = sum(counts[t].values())
        if row_total == 0:
            continue
        row_str = f"{t:<{col_w}s}" + "".join(
            f"{100*counts[t][p]/row_total:>{col_w-1}.1f}%" for p in CLASS_ORDER
        )
        print(row_str)


def evaluate(csv_path, model, umbral_eating=0.5):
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
    pred_eating = (preds["eating"].reshape(-1) >= umbral_eating).astype(int)

    print(f"\n=== {os.path.basename(csv_path)} ({n} clips) ===")
    print(f"Umbral eating: {umbral_eating:g}   (aireador: 0.5)")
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

    print_confusion_matrix(labels, pred_aireador, pred_eating)

    # Lo que le llega a la maquina de estados: picos aislados, flicker y
    # calibracion del porcentaje. Todo por clip arriba es ciego a esto.
    reportar_temporal(preds["eating"], labels, rows, umbral=umbral_eating)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="best",
                     help="best = mejor epoca segun MONITOR_METRIC (val_eating_loss); final = ultima epoca; "
                          "best_aireador = mejor epoca segun val_aireador_loss (default best); "
                          "o la ruta a un .keras cualquiera (ej. un modelo anterior guardado aparte)")
    ap.add_argument("--umbral-eating", type=float, default=0.5,
                     help="umbral de la cabeza eating (default 0.5, el neutro de entrenamiento). Usar el "
                          "mismo que UMBRAL_EATING del Monitor para medir lo que se usa en produccion; "
                          "elegirlo con threshold_sweep.py")
    args = ap.parse_args()

    if args.model in ("best", "final"):
        model_path = os.path.join(MODEL_OUT_DIR, f"{args.model}_model.keras")
    elif args.model == "best_aireador":
        model_path = os.path.join(MODEL_OUT_DIR, "best_aireador.keras")
    else:
        model_path = args.model
    if not os.path.exists(model_path):
        raise SystemExit(f"No existe {model_path}. Corre train.py primero o revisa la ruta.")
    print(f"Cargando modelo desde {model_path}...")
    model = tf.keras.models.load_model(model_path)
    print("Modelo cargado.")

    any_evaluated = False
    for split in ("val", "test"):
        csv_path = os.path.join(SPLITS_DIR, f"{split}.csv")
        if os.path.exists(csv_path):
            evaluate(csv_path, model, args.umbral_eating)
            any_evaluated = True
        else:
            print(f"[aviso] no existe {csv_path}, se omite")

    if not any_evaluated:
        print("No hay val.csv ni test.csv para evaluar. Corre split_dataset.py primero.")


if __name__ == "__main__":
    main()
