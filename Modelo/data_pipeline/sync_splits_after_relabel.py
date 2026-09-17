"""
Actualiza splits/{train,val,test}.csv despues de mover clips a mano entre
carpetas de clase (reetiquetado por escucha) SIN volver a sortear los splits.

Por que no correr split_dataset.py: ese script reparte las sesiones al azar
(con semilla) segun el conjunto de clips de cada clase; al cambiar ese
conjunto, el sorteo puede mover sesiones de train a val o al reves. Para
medir cuanto del falso positivo era etiqueta y cuanto es modelo hay que
evaluar el MISMO modelo sobre las MISMAS sesiones, solo con las etiquetas
corregidas. Este script hace exactamente eso:

  - clip cuya ruta ya no existe pero cuyo nombre aparece en otra carpeta de
    clase -> se actualiza la ruta y la etiqueta (queda en el mismo split);
  - clip cuya ruta ya no existe y no esta en ninguna carpeta de clase
    (cuarentena: _descartados_sesiones_dudosas, _ruido_golpes, etc.) -> se
    quita del CSV;
  - todo lo demas queda igual.

Guarda copia de cada CSV como <split>.csv.bak_<fecha>. Por defecto es
dry-run; con --apply escribe.

Uso (desde la raiz del repo):
    python data_pipeline/sync_splits_after_relabel.py
    python data_pipeline/sync_splits_after_relabel.py --apply
"""
import os
import sys
import csv
import argparse
import datetime
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from config import (ROOT_DIR, SPLITS_DIR, CLASS_EATING, CLASS_REPOSE,
                    CLASS_REPOSE_AIREATION, CLASS_EATING_AIREATION_REAL)
from audio_io import list_class_wavs

CLASS_LABELS = [
    (CLASS_EATING, "eating"),
    (CLASS_REPOSE, "repose"),
    (CLASS_REPOSE_AIREATION, "repose_aireation"),
    (CLASS_EATING_AIREATION_REAL, "eating_aireation"),
]


def indexar_por_nombre():
    """nombre de archivo -> (ruta actual, etiqueta) para las 4 clases reales."""
    idx = {}
    for folder, label in CLASS_LABELS:
        for p in list_class_wavs(ROOT_DIR, folder):
            nombre = os.path.basename(p)
            if nombre in idx:
                print(f"  [aviso] nombre repetido en dos clases, se usa el primero: {nombre}")
                continue
            idx[nombre] = (p, label)
    return idx


def sincronizar(csv_path, idx, apply):
    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        campos = reader.fieldnames
        rows = list(reader)

    nuevas, movidos, quitados = [], Counter(), Counter()
    for r in rows:
        if os.path.exists(r["file"]):
            nuevas.append(r)
            continue
        hit = idx.get(os.path.basename(r["file"]))
        if hit is None:
            quitados[(r["label"], r["session"])] += 1
            continue
        nueva_ruta, nueva_label = hit
        movidos[(r["label"], nueva_label, r["session"])] += 1
        r = dict(r, file=nueva_ruta, label=nueva_label)
        nuevas.append(r)

    print(f"\n=== {os.path.basename(csv_path)}: {len(rows)} -> {len(nuevas)} clips ===")
    if movidos:
        print("  reetiquetados (se quedan en este split):")
        for (de, a, ses), n in sorted(movidos.items(), key=lambda kv: -kv[1]):
            print(f"    {n:4d}  {ses}  {de} -> {a}")
    if quitados:
        print("  quitados (en cuarentena, fuera de las carpetas de clase):")
        for (lbl, ses), n in sorted(quitados.items(), key=lambda kv: -kv[1]):
            print(f"    {n:4d}  {ses}  {lbl}")
    if not movidos and not quitados:
        print("  sin cambios")
        return

    if apply:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
        bak = f"{csv_path}.bak_{stamp}"
        os.replace(csv_path, bak)
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=campos)
            w.writeheader()
            w.writerows(nuevas)
        print(f"  escrito. copia anterior en {bak}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="escribe los CSV (por defecto solo muestra)")
    ap.add_argument("--splits", default="train,val,test")
    args = ap.parse_args()

    print("Indexando carpetas de clase...")
    idx = indexar_por_nombre()
    print(f"  {len(idx)} clips reales en {ROOT_DIR}")

    for split in args.splits.split(","):
        p = os.path.join(SPLITS_DIR, f"{split.strip()}.csv")
        if os.path.exists(p):
            sincronizar(p, idx, args.apply)
        else:
            print(f"[aviso] no existe {p}")

    if not args.apply:
        print("\nDry-run. Repite con --apply para escribir los CSV.")
    else:
        print("\nAhora: python data_pipeline/build_aux_cache.py  (las rutas nuevas no estan en la cache)")
        print("Luego: python model/evaluate.py --model best  y  python model/diagnose_fp_by_session.py")


if __name__ == "__main__":
    main()
