"""
Escanea todas las clases y reporta que archivos .wav estan corruptos, vacios
o truncados (comun en datasets grandes de campo). No modifica ni borra nada,
solo diagnostica.

Uso (desde la raiz del repo):
    python data_pipeline/check_audio_files.py
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config/audio_io

from config import (
    ROOT_DIR, CLASS_EATING, CLASS_REPOSE, CLASS_REPOSE_AIREATION, CLASS_EATING_AIREATION_REAL,
)
from audio_io import list_class_wavs, load_wav

CLASSES = [CLASS_EATING, CLASS_REPOSE, CLASS_REPOSE_AIREATION, CLASS_EATING_AIREATION_REAL]

if __name__ == "__main__":
    total = 0
    bad = []

    for cls in CLASSES:
        paths = list_class_wavs(ROOT_DIR, cls)
        total += len(paths)
        print(f"{cls}: {len(paths)} archivos")
        for p in paths:
            try:
                load_wav(p)
            except RuntimeError as e:
                bad.append((p, str(e)))

    print(f"\nTotal escaneado: {total}")
    if not bad:
        print("Todos los archivos se leyeron correctamente. No hay corruptos.")
    else:
        print(f"\n{len(bad)} archivo(s) danado(s):\n")
        for path, err in bad:
            print(f"  {path}\n    -> {err}\n")
        print("Estos archivos hacen fallar a los demas scripts si no se saltan. "
              "Puedes borrarlos, volver a grabarlos, o dejarlos: los scripts que "
              "usan try_load_wav() ya los saltan automaticamente con un aviso.")
