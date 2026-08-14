"""
Construye tf.data.Dataset a partir de los manifiestos train.csv/val.csv/test.csv
que genera split_dataset.py. Convierte la etiqueta de 4 clases en 2 etiquetas
binarias independientes (aireador, eating) para las 2 cabezas del modelo.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config

import csv
from collections import Counter

import numpy as np
import tensorflow as tf

from config import BATCH_SIZE, RANDOM_SEED
from tf_features import extract_features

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


def build_dataset(csv_path, shuffle=False, batch_size=BATCH_SIZE, weighted=False):
    rows = read_manifest(csv_path)
    if not rows:
        raise ValueError(f"{csv_path} esta vacio")

    unknown = sorted(set(r["label"] for r in rows) - set(LABEL_TO_BINARY))
    if unknown:
        raise ValueError(f"Etiquetas no reconocidas en {csv_path}: {unknown}")

    files = [r["file"] for r in rows]
    aireador_labels = np.array([LABEL_TO_BINARY[r["label"]][0] for r in rows], dtype=np.float32)
    eating_labels = np.array([LABEL_TO_BINARY[r["label"]][1] for r in rows], dtype=np.float32)

    if weighted:
        sample_weights = np.array(compute_sample_weights(rows), dtype=np.float32)
        ds = tf.data.Dataset.from_tensor_slices((files, aireador_labels, eating_labels, sample_weights))

        def _map(path, a, e, w):
            feats = extract_features(path)
            return feats, {"aireador": a, "eating": e}, {"aireador": w, "eating": w}
    else:
        ds = tf.data.Dataset.from_tensor_slices((files, aireador_labels, eating_labels))

        def _map(path, a, e):
            feats = extract_features(path)
            return feats, {"aireador": a, "eating": e}

    if shuffle:
        ds = ds.shuffle(buffer_size=len(rows), seed=RANDOM_SEED, reshuffle_each_iteration=True)

    ds = ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds, len(rows)
