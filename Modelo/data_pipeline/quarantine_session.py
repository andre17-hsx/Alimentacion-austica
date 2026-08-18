"""
Saca de una clase TODOS los clips de una sesion (y opcionalmente un hidrofono
especifico), sin borrarlos -- los mueve a una carpeta de cuarentena fuera de
las 4 clases de entrenamiento. Util cuando confirmas (o sospechas fuerte,
por ejemplo por falta de logs de una fecha antigua) que una sesion completa
tiene un problema de etiquetado/calidad que no vale la pena resolver clip
por clip, sobre todo si ya tienes suficiente data limpia de otras fechas.

Por defecto corre en modo DRY-RUN (solo muestra que haria). Agrega --apply
para mover de verdad.

Uso (desde la raiz del repo):
    python data_pipeline/quarantine_session.py --class ultramix_repose_aireation --session 15_02_2026 --hydrophone 38
    python data_pipeline/quarantine_session.py --class ultramix_repose_aireation --session 15_02_2026 --hydrophone 38 --apply
"""
import os
import sys
import re
import shutil
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config/audio_io

from config import ROOT_DIR
from audio_io import list_class_wavs, hydrophone_id_from_path

DATE_RE = re.compile(r"(\d{2}_\d{2}_\d{4})")


def session_key_from_path(path):
    m = DATE_RE.search(os.path.basename(path))
    return m.group(1) if m else "unknown_date"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--class", dest="class_name", required=True,
                     help="nombre de la carpeta de clase, ej. ultramix_repose_aireation")
    ap.add_argument("--session", required=True, help="fecha de sesion a excluir, ej. 15_02_2026")
    ap.add_argument("--hydrophone", default=None, help="opcional: limitar a un hidrofono especifico, ej. 38")
    ap.add_argument("--apply", action="store_true", help="ejecuta el movimiento (por defecto es dry-run)")
    ap.add_argument("--dest-name", default="_descartados_sesiones_dudosas",
                     help="carpeta de cuarentena dentro de ROOT_DIR (default: _descartados_sesiones_dudosas)")
    args = ap.parse_args()

    paths = list_class_wavs(ROOT_DIR, args.class_name)
    matches = [
        p for p in paths
        if session_key_from_path(p) == args.session
        and (args.hydrophone is None or hydrophone_id_from_path(p) == args.hydrophone)
    ]

    if not matches:
        print("No se encontraron archivos que coincidan con esa sesion/hidrofono en esa clase.")
        return

    dest_dir = os.path.join(ROOT_DIR, args.dest_name, args.class_name)
    filtro = f"sesion={args.session}" + (f", hidrofono={args.hydrophone}" if args.hydrophone else "")
    print(f"{'[APLICANDO]' if args.apply else '[DRY-RUN, no se mueve nada todavia]'} "
          f"{len(matches)} archivo(s) de {args.class_name} ({filtro}) -> {dest_dir}\n")

    if args.apply:
        os.makedirs(dest_dir, exist_ok=True)

    for src in matches:
        dest = os.path.join(dest_dir, os.path.basename(src))
        if args.apply:
            if os.path.exists(dest):
                print(f"  [aviso] ya existe, se omite: {dest}")
                continue
            shutil.move(src, dest)
        else:
            print(f"  {src}\n    -> {dest}")

    if not args.apply:
        print(f"\nEsto fue un dry-run. Corre con --apply para mover de verdad los {len(matches)} archivos.")
    else:
        print(f"\nListo. {len(matches)} archivo(s) movido(s) a {dest_dir}.")
        print("Quedan fuera de las 4 clases de entrenamiento, pero siguen en disco por si quieres revisarlos despues.")


if __name__ == "__main__":
    main()
