"""
Lista los clips especificos de repose_aireation que el modelo clasifico como
falso positivo de "eating" (el chequeo critico de evaluate.py), ordenados por
la confianza del modelo (mas seguro primero) -- para escucharlos y confirmar
si el problema es el modelo (dispara con solo ruido de aireador) o el
etiquetado real de esos clips (quizas si hay actividad de comer/clicks que no
se registro como tal).

Modo auditoria (--por-tramo): se agrego tras escuchar los 11 FP de val
(hidrofono 38, 07/06 y 10/06): eran eating debil bajo aireador fuerte,
etiquetados como repose_aireation, y los clips VECINOS que quedaron justo bajo
0.5 sonaban igual. Es decir, el error de etiqueta es por tramos, no por clips
sueltos, y buscarlo con umbral 0.5 se pierde la mitad. Con --por-tramo el
listado se agrupa por sesion/hidrofono en orden cronologico, muestra tambien
los clips intermedios que NO pasaron el umbral (con su probabilidad), y
--min-prob permite bajar la vara a 0.3 para ver el tramo completo. Pensado
para correrse sobre train, donde probablemente hay mas tramos como esos.

Solo se puntuan los clips de la clase pedida (--label), no todo el split:
sobre train eso evita pasar por el modelo miles de sinteticos que no
interesan aqui.

Guarda tambien la lista COMPLETA de marcados en un CSV, no solo los que se
imprimen en pantalla.

Uso (desde la raiz del repo):
    python model/list_eating_false_positives.py               # test.csv, top 20
    python model/list_eating_false_positives.py --split val    # val.csv
    python model/list_eating_false_positives.py --top 40       # mostrar mas
    python model/list_eating_false_positives.py --session 15_02_2026 --hydrophone 38  # solo esa sesion/hidrofono
    python model/list_eating_false_positives.py --split train --min-prob 0.3 --por-tramo   # auditoria de etiquetas
    python model/list_eating_false_positives.py --split train --label repose --min-prob 0.3 --por-tramo
"""
import os
import sys
import csv
import argparse
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config

import numpy as np
import tensorflow as tf

from config import MODEL_OUT_DIR, SPLITS_DIR, TF_MAX_CPU_THREADS

if TF_MAX_CPU_THREADS:
    tf.config.threading.set_intra_op_parallelism_threads(TF_MAX_CPU_THREADS)
    tf.config.threading.set_inter_op_parallelism_threads(max(1, TF_MAX_CPU_THREADS // 2))

from dataset import build_dataset, read_manifest
from temporal_metrics import timestamp_from_path, MAX_GAP_S

# Cuantos clips seguidos por debajo de --min-prob cierran un tramo. Con 2, un
# hueco de un clip (lo que se vio en val) no parte el tramo en dos.
MAX_HUECO_CLIPS = 2


def imprimir_por_tramo(rows, prob_eating, marcado):
    """Agrupa por sesion/hidrofono, ordena por hora y muestra cada tramo con
    sus clips intermedios, para escucharlos de corrido."""
    grupos = {}
    for i, r in enumerate(rows):
        ts = timestamp_from_path(r["file"])
        if ts is None:
            continue
        grupos.setdefault((r["session"], r["hydrophone"]), []).append((ts, i))

    n_tramos = 0
    for clave in sorted(grupos, key=str):
        items = sorted(grupos[clave])
        idx = [i for _, i in items]
        tss = [t for t, _ in items]

        # Tramos: empiezan en un clip marcado y se cierran tras MAX_HUECO_CLIPS
        # seguidos sin marcar o tras un hueco temporal real.
        tramos = []
        k = 0
        while k < len(idx):
            if not marcado[idx[k]]:
                k += 1
                continue
            ini = k
            fin = k
            sin_marca = 0
            j = k + 1
            while j < len(idx):
                if (tss[j] - tss[j - 1]).total_seconds() > MAX_GAP_S:
                    break
                if marcado[idx[j]]:
                    fin = j
                    sin_marca = 0
                else:
                    sin_marca += 1
                    if sin_marca >= MAX_HUECO_CLIPS:
                        break
                j += 1
            tramos.append((ini, fin))
            k = fin + 1

        for ini, fin in tramos:
            n_tramos += 1
            n_marc = sum(marcado[idx[k]] for k in range(ini, fin + 1))
            print(f"\n[{clave[0]} hid {clave[1]}]  {tss[ini]:%H:%M:%S} - {tss[fin]:%H:%M:%S}  "
                  f"({fin - ini + 1} clips, {n_marc} marcados)")
            for k in range(ini, fin + 1):
                i = idx[k]
                marca = "*" if marcado[i] else " "
                print(f"   {marca} {prob_eating[i]:.3f}  {os.path.basename(rows[i]['file'])}")
    print(f"\n{n_tramos} tramo(s). '*' = supera --min-prob; los demas son vecinos dentro del tramo.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--label", default="repose_aireation", choices=["repose_aireation", "repose"],
                     help="clase real a auditar (default repose_aireation)")
    ap.add_argument("--min-prob", type=float, default=0.5,
                     help="probabilidad de eating a partir de la cual se marca un clip (default 0.5)")
    ap.add_argument("--por-tramo", action="store_true",
                     help="agrupar por sesion/hidrofono en orden cronologico, mostrando tambien los vecinos no marcados")
    ap.add_argument("--top", type=int, default=20, help="cuantos mostrar en consola (default 20; ignorado con --por-tramo)")
    ap.add_argument("--session", default=None,
                     help="filtra solo esta sesion (fecha tal como aparece en la columna 'session' del CSV, ej. 15_02_2026)")
    ap.add_argument("--hydrophone", default=None, help="filtra solo este hidrofono (ej. 38)")
    args = ap.parse_args()

    model_path = os.path.join(MODEL_OUT_DIR, "best_model.keras")
    if not os.path.exists(model_path):
        raise SystemExit(f"No existe {model_path}. Corre train.py primero.")

    csv_path = os.path.join(SPLITS_DIR, f"{args.split}.csv")
    if not os.path.exists(csv_path):
        raise SystemExit(f"No existe {csv_path}. Corre split_dataset.py primero.")

    # Filtrar ANTES de puntuar: solo la clase pedida (y sesion/hidrofono si se
    # dieron). build_dataset lee de un CSV, asi que se escribe uno temporal.
    todas = read_manifest(csv_path)
    sel = [r for r in todas if r["label"] == args.label]
    if args.session:
        sel = [r for r in sel if r["session"] == args.session]
    if args.hydrophone:
        sel = [r for r in sel if r["hydrophone"] == args.hydrophone]
    if not sel:
        raise SystemExit(f"No hay clips de {args.label} en {args.split}.csv con el filtro pedido.")
    print(f"{len(sel)} clips de {args.label} en {args.split}.csv (de {len(todas)} totales)")

    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, newline="", encoding="utf-8") as tmp:
        w = csv.DictWriter(tmp, fieldnames=list(todas[0].keys()))
        w.writeheader()
        w.writerows(sel)
        tmp_path = tmp.name
    try:
        ds, rows = build_dataset(tmp_path, shuffle=False, weighted=False)
    finally:
        os.unlink(tmp_path)

    print(f"Cargando modelo desde {model_path}...")
    model = tf.keras.models.load_model(model_path)
    print(f"Corriendo predicciones sobre {len(rows)} clips...")
    preds = model.predict(ds, verbose=1)
    prob_eating = preds["eating"].reshape(-1)

    marcado = prob_eating >= args.min_prob
    fp_idx = [i for i in range(len(rows)) if marcado[i]]

    if not fp_idx:
        print(f"\nNingun clip de {args.label} supera prob_eating >= {args.min_prob} con el filtro pedido.")
        return

    print(f"\n{len(fp_idx)} clips de {args.label} con prob_eating >= {args.min_prob} en {args.split}.csv.")

    if args.por_tramo:
        imprimir_por_tramo(rows, prob_eating, marcado)
    else:
        fp_idx.sort(key=lambda i: -prob_eating[i])  # mas "seguro" el modelo primero
        top = fp_idx[:args.top]
        print(f"Mostrando los {len(top)} donde el modelo estuvo MAS seguro de que era eating "
              f"(mas informativos para escuchar primero):\n")
        for i in top:
            print(f"  prob_eating={prob_eating[i]:.3f}  {rows[i]['file']}")

    # nombre de salida distinto cuando se filtra, para no pisar la lista completa sin filtrar
    suffix = ""
    if args.label != "repose_aireation":
        suffix += f"_{args.label}"
    if args.session:
        suffix += f"_session{args.session}"
    if args.hydrophone:
        suffix += f"_hid{args.hydrophone}"
    if args.min_prob != 0.5:
        suffix += f"_min{args.min_prob:g}"
    out_path = os.path.join(SPLITS_DIR, f"eating_false_positives_{args.split}{suffix}.csv")
    # Agrupado por sesion/hidrofono y en orden cronologico, para escuchar por
    # tramos; la probabilidad va como columna, no como orden.
    def _orden(i):
        ts = timestamp_from_path(rows[i]["file"])
        return (rows[i]["session"], rows[i]["hydrophone"], ts is None, ts or 0)
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["session", "hydrophone", "hora", "prob_eating", "file"])
        for i in sorted(fp_idx, key=_orden):
            ts = timestamp_from_path(rows[i]["file"])
            hora = f"{ts:%H:%M:%S}" if ts else ""
            writer.writerow([rows[i]["session"], rows[i]["hydrophone"], hora,
                             f"{prob_eating[i]:.4f}", rows[i]["file"]])
    print(f"\nLista completa ({len(fp_idx)} archivos) guardada en {out_path}")


if __name__ == "__main__":
    main()
