"""
Saca de Repose los clips senalados como sospechosos por aireador_detector.py,
movindolos a una carpeta de cuarentena FUERA de las 4 clases de entrenamiento
(no a Repose_aireation) -- para el caso confirmado por escucha de que el
"ruido" no es aireacion ambiente, sino ruido de la senal/hardware (hidrofono
o tarjeta de sonido fallando durante esa grabacion). Ese tipo de ruido no
representa ninguna clase real, asi que no debe ir a ningun lado del dataset
de entrenamiento -- solo afuera.

La carpeta de cuarentena queda en disco (no se borra nada) para que puedas
revisar despues si quieres diagnosticar el problema de hardware, o borrarla
tu mismo cuando confirmes que no la necesitas.

Recalcula el mismo umbral y el mismo orden que aireador_detector.py, asi que
el "top N" que mueve es exactamente el mismo conjunto que ya escuchaste ahi.

Por defecto corre en modo DRY-RUN (solo muestra que haria, no mueve nada).
Agrega --apply para ejecutar el movimiento de verdad.

Uso (desde la raiz del repo):
    python data_pipeline/quarantine_repose_outliers.py              # dry-run
    python data_pipeline/quarantine_repose_outliers.py --apply      # mueve de verdad
    python data_pipeline/quarantine_repose_outliers.py --apply --top 15   # si confirmaste mas de 10
"""
import os
import sys
import shutil
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config/audio_io

import numpy as np

from config import ROOT_DIR, CLASS_REPOSE, CLASS_REPOSE_AIREATION
from audio_io import list_class_wavs
from aireador_detector import _safe_band_energies

QUARANTINE_DIR_NAME = "_descartados_ruido_hidrofono"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="ejecuta el movimiento (por defecto es dry-run)")
    ap.add_argument("--top", type=int, default=10,
                     help="cuantos de los mas sospechosos mover (default 10, igual al reporte de aireador_detector.py)")
    ap.add_argument("--dest-name", default=QUARANTINE_DIR_NAME,
                     help=f"nombre de la carpeta de cuarentena dentro de ROOT_DIR (default: {QUARANTINE_DIR_NAME})")
    args = ap.parse_args()

    off_paths = list_class_wavs(ROOT_DIR, CLASS_REPOSE)
    on_paths = list_class_wavs(ROOT_DIR, CLASS_REPOSE_AIREATION)

    off_files, off_vals = _safe_band_energies(off_paths)
    _, on_vals = _safe_band_energies(on_paths)
    threshold = (off_vals.mean() + on_vals.mean()) / 2.0

    wrong_idx = np.where(off_vals >= threshold)[0]
    wrong_idx = wrong_idx[np.argsort(-off_vals[wrong_idx])][:args.top]

    if len(wrong_idx) == 0:
        print("No hay clips por encima del umbral en Repose. Nada que mover.")
        return

    dest_dir = os.path.join(ROOT_DIR, args.dest_name)
    print(f"{'[APLICANDO]' if args.apply else '[DRY-RUN, no se mueve nada todavia]'} "
          f"{len(wrong_idx)} archivo(s) de {CLASS_REPOSE} -> {args.dest_name} (fuera del dataset de entrenamiento):\n")

    if args.apply:
        os.makedirs(dest_dir, exist_ok=True)

    for i in wrong_idx:
        src = off_files[i]
        dest = os.path.join(dest_dir, os.path.basename(src))
        print(f"  {off_vals[i]:6.1f} dB  {src}\n           -> {dest}")
        if args.apply:
            if os.path.exists(dest):
                print(f"    [aviso] ya existe un archivo con ese nombre en destino, se omite: {dest}")
                continue
            shutil.move(src, dest)

    if not args.apply:
        print("\nEsto fue un dry-run, no se movio nada. Corre con --apply para mover los archivos de verdad.")
    else:
        print(f"\nListo. {len(wrong_idx)} archivo(s) movido(s) a {dest_dir}.")
        print("Quedan fuera de las 4 clases de entrenamiento, pero siguen en disco por si quieres revisarlos.")
        print("Si confirmas que no los necesitas, puedes borrar esa carpeta tu mismo.")


if __name__ == "__main__":
    main()
