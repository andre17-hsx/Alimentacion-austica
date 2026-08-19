"""
Lista los clips de una celda especifica de la matriz de confusion (clase real
X, clase predicha Y), ordenados por que tan "seguro" estaba el modelo de esa
prediccion equivocada -- para escucharlos y diagnosticar la causa. Generaliza
list_eating_false_positives.py a cualquier par (real, predicho), no solo
repose_aireation -> eating.

Guarda tambien la lista COMPLETA de esa celda en un CSV.

Uso (desde la raiz del repo):
    python model/list_confusion_examples.py --true repose --pred eating
    python model/list_confusion_examples.py --true eating --pred repose --split val
    python model/list_confusion_examples.py --true eating --pred repose --split val --top 30
"""
import os
import sys
import csv
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config

import tensorflow as tf

from config import MODEL_OUT_DIR, SPLITS_DIR, TF_MAX_CPU_THREADS

if TF_MAX_CPU_THREADS:
    tf.config.threading.set_intra_op_parallelism_threads(TF_MAX_CPU_THREADS)
    tf.config.threading.set_inter_op_parallelism_threads(max(1, TF_MAX_CPU_THREADS // 2))

from dataset import build_dataset, LABEL_TO_BINARY

CLASS_CHOICES = list(LABEL_TO_BINARY.keys())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--true", required=True, choices=CLASS_CHOICES, help="clase real (fila de la matriz)")
    ap.add_argument("--pred", required=True, choices=CLASS_CHOICES, help="clase predicha (columna de la matriz)")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--top", type=int, default=20, help="cuantos mostrar en consola (default 20)")
    args = ap.parse_args()

    if args.true == args.pred:
        raise SystemExit("--true y --pred no pueden ser iguales -- eso es un acierto, no una confusion.")

    model_path = os.path.join(MODEL_OUT_DIR, "best_model.keras")
    if not os.path.exists(model_path):
        raise SystemExit(f"No existe {model_path}. Corre train.py primero.")
    print(f"Cargando modelo desde {model_path}...")
    model = tf.keras.models.load_model(model_path)
    print("Modelo cargado.")

    csv_path = os.path.join(SPLITS_DIR, f"{args.split}.csv")
    if not os.path.exists(csv_path):
        raise SystemExit(f"No existe {csv_path}. Corre split_dataset.py primero.")

    ds, rows = build_dataset(csv_path, shuffle=False, weighted=False)
    print(f"Corriendo predicciones sobre {len(rows)} clips de {args.split}.csv...")
    preds = model.predict(ds, verbose=1)
    prob_aireador = preds["aireador"].reshape(-1)
    prob_eating = preds["eating"].reshape(-1)
    pred_aireador = (prob_aireador >= 0.5).astype(int)
    pred_eating = (prob_eating >= 0.5).astype(int)

    true_a, true_e = LABEL_TO_BINARY[args.true]
    pred_a, pred_e = LABEL_TO_BINARY[args.pred]

    match_idx = [
        i for i, r in enumerate(rows)
        if r["label"] == args.true and pred_aireador[i] == pred_a and pred_eating[i] == pred_e
    ]

    if not match_idx:
        print(f"\nNo hay clips reales={args.true} clasificados como {args.pred} en {args.split}.csv.")
        return

    # "mas seguro del error" = prob mas lejos del valor correcto en las 2 cabezas combinadas
    def wrongness(i):
        return abs(prob_aireador[i] - true_a) + abs(prob_eating[i] - true_e)

    match_idx.sort(key=lambda i: -wrongness(i))
    top = match_idx[:args.top]

    print(f"\n{len(match_idx)} clips reales={args.true} clasificados como {args.pred} en {args.split}.csv.")
    print(f"Mostrando los {len(top)} donde el modelo estuvo mas 'seguro' del error:\n")
    for i in top:
        print(f"  prob_aireador={prob_aireador[i]:.3f}  prob_eating={prob_eating[i]:.3f}  {rows[i]['file']}")

    out_path = os.path.join(SPLITS_DIR, f"confusion_{args.true}_as_{args.pred}_{args.split}.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file", "prob_aireador", "prob_eating"])
        for i in match_idx:
            writer.writerow([rows[i]["file"], f"{prob_aireador[i]:.4f}", f"{prob_eating[i]:.4f}"])
    print(f"\nLista completa ({len(match_idx)} archivos) guardada en {out_path}")


if __name__ == "__main__":
    main()
