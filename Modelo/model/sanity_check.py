"""
Chequeo rapido (segundos, no entrena nada) para detectar problemas de forma/tipo
antes de lanzar train.py, que puede tardar horas. Corre esto primero.

Uso (desde la raiz del repo): python model/sanity_check.py
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config/audio_io

import numpy as np
import tensorflow as tf

from config import ROOT_DIR, CLASS_EATING, N_MELS, TF_MAX_CPU_THREADS

if TF_MAX_CPU_THREADS:
    tf.config.threading.set_intra_op_parallelism_threads(TF_MAX_CPU_THREADS)
    tf.config.threading.set_inter_op_parallelism_threads(max(1, TF_MAX_CPU_THREADS // 2))
from tf_features import extract_features, frames_count, N_SAMPLES
from model import build_model
from audio_io import list_class_wavs, try_load_wav


def _find_valid_wavs(paths, n=2, max_scan=200):
    """Escanea hasta max_scan archivos buscando n que se puedan leer, en vez
    de asumir que los primeros del listado sirven (en un dataset grande
    siempre hay algun corrupto/vacio)."""
    valid = []
    for p in paths[:max_scan]:
        x, _ = try_load_wav(p)
        if x is not None:
            valid.append(p)
            if len(valid) >= n:
                break
    return valid


print(f"TensorFlow version: {tf.__version__}")
print(f"N_SAMPLES esperado por clip: {N_SAMPLES}")
print(f"frames_count() (eje tiempo del espectrograma): {frames_count()}")
print(f"N_MELS: {N_MELS}")

wavs = list_class_wavs(ROOT_DIR, CLASS_EATING)
if not wavs:
    raise SystemExit(f"No se encontraron wavs en {ROOT_DIR}/{CLASS_EATING}; revisa config.ROOT_DIR")

valid_wavs = _find_valid_wavs(wavs, n=2)
if len(valid_wavs) < 2:
    raise SystemExit(
        f"No se encontraron 2 wavs legibles entre los primeros {min(200, len(wavs))} de "
        f"{CLASS_EATING}. Corre data_pipeline/check_audio_files.py para diagnosticar."
    )

sample_path = valid_wavs[0]
print(f"\n[Paso 1/3] Probando extract_features() con: {sample_path}")
feats = extract_features(sample_path)
print(f"Shape obtenida: {feats.shape}  dtype: {feats.dtype}")
expected_shape = (frames_count(), N_MELS, 1)
assert tuple(feats.shape) == expected_shape, f"Shape inesperada: {feats.shape} != {expected_shape}"
assert not np.any(np.isnan(feats.numpy())), "El espectrograma tiene NaNs"
print("OK: forma y valores del espectrograma correctos")

print("\n[Paso 2/3] Construyendo modelo...")
model = build_model()
model.summary()

print("\n[Paso 3/3] Probando forward pass con un batch de 2 clips reales...")
batch = tf.stack([extract_features(valid_wavs[0]), extract_features(valid_wavs[1])])
out = model(batch, training=False)
print({k: v.shape for k, v in out.items()})
print("OK: forward pass sin errores")

print("\nTodo listo. Si esto corrio sin errores, train.py deberia funcionar "
      "(los errores de forma/tipo, que son los mas comunes, ya estan descartados).")
