"""
Construye tf.data.Dataset a partir de los manifiestos train.csv/val.csv/test.csv
que genera split_dataset.py. Convierte la etiqueta de 4 clases en 2 etiquetas
binarias independientes (aireador, eating) para las 2 cabezas del modelo.
"""
import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)                                # config, audio_io
sys.path.insert(0, os.path.join(_REPO_ROOT, "data_pipeline"))  # preprocess

import csv
from collections import Counter

import numpy as np
import tensorflow as tf

from config import (BATCH_SIZE, RANDOM_SEED, HARD_NEGATIVE_SESSIONS, HARD_NEGATIVE_LABELS,
                    HARD_NEGATIVE_FACTOR, TF_MAX_CPU_THREADS)
from tf_features import extract_features_cached
from audio_io import try_load_wav
from build_aux_cache import aux_matrix_for, contexto_para_rows  # splits/aux_cache.csv

# label -> (aireador_on, eating_on)
LABEL_TO_BINARY = {
    "repose": (0, 0),
    "repose_aireation": (1, 0),
    "eating": (0, 1),
    "eating_aireation": (1, 1),
}


def read_manifest(csv_path):
    with open(csv_path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def compute_sample_weights(rows):
    """Balanceo por frecuencia inversa de la combinacion de 4 clases, para
    compensar que lo sintetico puede generar muchas mas muestras de
    eating_aireation que las otras clases tienen de forma natural."""
    counts = Counter(r["label"] for r in rows)
    n_total = len(rows)
    n_classes = len(counts)
    weight_by_label = {lbl: n_total / (n_classes * c) for lbl, c in counts.items()}
    return [weight_by_label[r["label"]] for r in rows]


def es_negativo_dificil(r):
    """True si el clip es de una sesion de HARD_NEGATIVE_SESSIONS (y de ese
    hidrofono, si se indica) con etiqueta en HARD_NEGATIVE_LABELS."""
    if r["label"] not in HARD_NEGATIVE_LABELS:
        return False
    return any(r.get("session") == ses and (hid is None or r.get("hydrophone") == hid)
               for ses, hid in HARD_NEGATIVE_SESSIONS)


def compute_eating_weights(rows, base):
    """Pesos de la cabeza eating: los de clase (`base`) multiplicados por
    HARD_NEGATIVE_FACTOR en los negativos dificiles. Imprime cuantos hay por
    sesion para ver en el log de la corrida que se aplico."""
    if HARD_NEGATIVE_FACTOR == 1.0:
        return list(base)
    marcados = Counter()
    out = []
    for r, w in zip(rows, base):
        if es_negativo_dificil(r):
            marcados[(r.get("session"), r.get("hydrophone"))] += 1
            w = w * HARD_NEGATIVE_FACTOR
        out.append(w)
    total = sum(marcados.values())
    print(f"  negativos dificiles: {total} clips con peso x{HARD_NEGATIVE_FACTOR:g} en la cabeza eating")
    for (ses, hid), n in sorted(marcados.items()):
        print(f"    {ses} hid {hid}: {n}")
    faltan = [s for s in HARD_NEGATIVE_SESSIONS
              if not any(k[0] == s[0] and (s[1] is None or k[1] == s[1]) for k in marcados)]
    if faltan:
        print(f"  [aviso] sin clips en este split: {faltan}")
    return out


def _filter_unreadable(rows, csv_path):
    """Valida cada archivo con nuestro propio lector (rapido, sin TF) ANTES de
    construir el pipeline de tf.data. Un archivo corrupto que llegue hasta
    tf.audio.decode_wav tumba train.py/evaluate.py a mitad de una corrida que
    puede durar horas -- mejor descartarlo aqui, una sola vez, al construir
    el dataset."""
    total = len(rows)
    progress_step = max(1, total // 20)
    print(f"  validando {total} archivos de {os.path.basename(csv_path)}...")
    valid_rows = []
    for i, r in enumerate(rows, start=1):
        x, _ = try_load_wav(r["file"])
        if x is not None:
            valid_rows.append(r)
        if i % progress_step == 0 or i == total:
            print(f"    [{i}/{total}] {100*i/total:.0f}%")
    n_skipped = total - len(valid_rows)
    if n_skipped:
        print(f"  [aviso] {n_skipped} archivo(s) saltado(s) por estar corruptos/vacios")
    return valid_rows


def build_dataset(csv_path, shuffle=False, batch_size=BATCH_SIZE, weighted=False):
    rows = read_manifest(csv_path)
    if not rows:
        raise ValueError(f"{csv_path} esta vacio")

    unknown = sorted(set(r["label"] for r in rows) - set(LABEL_TO_BINARY))
    if unknown:
        raise ValueError(f"Etiquetas no reconocidas en {csv_path}: {unknown}")

    rows = _filter_unreadable(rows, csv_path)
    if not rows:
        raise ValueError(f"Todos los archivos en {csv_path} estan corruptos o vacios")

    files = [r["file"] for r in rows]
    aireador_labels = np.array([LABEL_TO_BINARY[r["label"]][0] for r in rows], dtype=np.float32)
    eating_labels = np.array([LABEL_TO_BINARY[r["label"]][1] for r in rows], dtype=np.float32)
    # 4 auxiliares base por clip (cache) + las de sus 2 clips anteriores +
    # contador de vecinos = lo que espera la entrada aux_features del modelo.
    aux_matrix = contexto_para_rows(rows, aux_matrix_for(files))

    if weighted:
        base = compute_sample_weights(rows)
        w_aire = np.array(base, dtype=np.float32)
        w_eat = np.array(compute_eating_weights(rows, base), dtype=np.float32)
        ds = tf.data.Dataset.from_tensor_slices((files, aux_matrix, aireador_labels, eating_labels, w_aire, w_eat))

        def _map(path, aux_in, a, e, wa, we):
            spec, aux = extract_features_cached(path, aux_in)
            x = {"log_mel_spectrogram": spec, "aux_features": aux}
            return x, {"aireador": a, "eating": e}, {"aireador": wa, "eating": we}
    else:
        ds = tf.data.Dataset.from_tensor_slices((files, aux_matrix, aireador_labels, eating_labels))

        def _map(path, aux_in, a, e):
            spec, aux = extract_features_cached(path, aux_in)
            x = {"log_mel_spectrogram": spec, "aux_features": aux}
            return x, {"aireador": a, "eating": e}

    if shuffle:
        ds = ds.shuffle(buffer_size=len(rows), seed=RANDOM_SEED, reshuffle_each_iteration=True)

    # Con AUTOTUNE, tf.data decide cuantos clips decodificar en paralelo y
    # cuantos batches tener listos, y en un servidor compartido eso puede llenar
    # la RAM (cada WAV de 30 s decodificado son ~5 MB antes del espectrograma).
    # Con TF_MAX_CPU_THREADS puesto se usan cantidades fijas y pequenas.
    paralelo = TF_MAX_CPU_THREADS or tf.data.AUTOTUNE
    adelanto = 2 if TF_MAX_CPU_THREADS else tf.data.AUTOTUNE
    ds = ds.map(_map, num_parallel_calls=paralelo)
    ds = ds.batch(batch_size)
    ds = ds.prefetch(adelanto)
    # devuelve `rows` (ya filtrado de corruptos, mismo orden que el dataset) en vez
    # de solo el conteo: quien llama lo necesita para alinear labels/predicciones
    # 1 a 1, sobre todo si shuffle=False (evaluate.py).
    return ds, rows
