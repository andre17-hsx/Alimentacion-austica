"""
Lista los clips especificos de repose_aireation que el modelo clasifico como
falso positivo de "eating" (el chequeo critico de evaluate.py), ordenados por
la confianza del modelo (mas seguro primero) -- para escucharlos y confirmar
si el problema es el modelo (dispara con solo ruido de aireador) o el
etiquetado real de esos clips (quizas si hay actividad de comer/clicks que no
se registro como tal).

Guarda tambien la lista COMPLETA de falsos positivos en un CSV, no solo los
que se imprimen en pantalla.

Uso (desde la raiz del repo):
    python model/list_eating_false_positives.py               # test.csv, top 20
    python model/list_eating_false_positives.py --split val    # val.csv
    python model/list_eating_false_positives.py --top 40       # mostrar mas
    python model/list_eating_false_positives.py --session 15_02_2026 --hydrophone 38  # solo esa sesion/hidrofono
"""
import os
import sys
import csv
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
    ap.add_argument("--top", type=int, default=20, help="cuantos mostrar en consola (default 20)")
    ap.add_argument("--session", default=None,
                     help="filtra solo esta sesion (fecha tal como aparece en la columna 'session' del CSV, ej. 15_02_2026)")
    ap.add_argument("--hydrophone", default=None, help="filtra solo este hidrofono (ej. 38)")
    args = ap.parse_args()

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
    prob_eating = preds["eating"].reshape(-1)

    fp_idx = [i for i, r in enumerate(rows) if r["label"] == "repose_aireation" and prob_eating[i] >= 0.5]
    if args.session:
        fp_idx = [i for i in fp_idx if rows[i]["session"] == args.session]
    if args.hydrophone:
        fp_idx = [i for i in fp_idx if rows[i]["hydrophone"] == args.hydrophone]

    if not fp_idx:
        print("\nNo hay falsos positivos de 'eating' en repose_aireation que cumplan el filtro pedido.")
        return

    fp_idx.sort(key=lambda i: -prob_eating[i])  # mas "seguro" el modelo primero
    top = fp_idx[:args.top]

    print(f"\n{len(fp_idx)} falsos positivos totales en {args.split}.csv.")
    print(f"Mostrando los {len(top)} donde el modelo estuvo MAS seguro de que era eating "
          f"(mas informativos para escuchar primero):\n")
    for i in top:
        print(f"  prob_eating={prob_eating[i]:.3f}  {rows[i]['file']}")

    # nombre de salida distinto cuando se filtra, para no pisar la lista completa sin filtrar
    suffix = ""
    if args.session:
        suffix += f"_session{args.session}"
    if args.hydrophone:
        suffix += f"_hid{args.hydrophone}"
    out_path = os.path.join(SPLITS_DIR, f"eating_false_positives_{args.split}{suffix}.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file", "prob_eating"])
        for i in fp_idx:
            writer.writerow([rows[i]["file"], f"{prob_eating[i]:.4f}"])
    print(f"\nLista completa ({len(fp_idx)} archivos) guardada en {out_path}")


if __name__ == "__main__":
    main()
