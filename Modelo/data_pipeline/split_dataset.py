"""
Split train/val/test que evita data leakage: agrupa los clips por sesion de
grabacion (fecha extraida del nombre de archivo) antes de dividir, para que
clips de la misma sesion no queden repartidos entre train y test (lo cual
sobreestimaria el desempeno real).

Tratamiento especial de eating_aireation (clave para no repetir el problema de
generalizacion que motivo este pipeline):
  - Los clips SINTETICOS (generados por augment_mix.py) van 100% a train.
  - Los clips REALES de eating_aireation (carpeta CLASS_EATING_AIREATION_REAL,
    los que etiquetes a mano) NUNCA van a train: se reparten solo entre val y
    test. Sirven para medir si el modelo entrenado con sintetico generaliza a
    audio real, no para entrenar directamente.

Asume nombres de archivo con fecha tipo "..._03_08_2026 14_21_10 - 14_21_40.wav".
Si tu convencion de nombres es distinta, ajusta `session_key_from_path`.
"""
import os
import sys
import re
import csv
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config/audio_io

from config import (
    ROOT_DIR, CLASS_EATING, CLASS_REPOSE, CLASS_REPOSE_AIREATION,
    CLASS_EATING_AIREATION_REAL, SYNTH_OUTPUT_DIR, SPLITS_DIR, RANDOM_SEED,
)
from audio_io import list_class_wavs, hydrophone_id_from_path

DATE_RE = re.compile(r"(\d{2}_\d{2}_\d{4})")


def session_key_from_path(path):
    """Clave de sesion = fecha (dia) extraida del nombre. Clips del mismo dia
    se tratan como una sola sesion para el split."""
    m = DATE_RE.search(os.path.basename(path))
    return m.group(1) if m else "unknown_date"


def build_manifest(root_dir, cls, label):
    print(f"  escaneando {cls}...")
    paths = list_class_wavs(root_dir, cls)
    total = len(paths)
    progress_step = max(1, total // 20)  # ~20 avisos por carpeta
    rows = []
    for i, p in enumerate(paths, start=1):
        rows.append({
            "file": p, "label": label, "hydrophone": hydrophone_id_from_path(p),
            "session": session_key_from_path(p), "source": "real",
        })
        if i % progress_step == 0 or i == total:
            print(f"    [{i}/{total}] {100*i/total:.0f}%")
    return rows


def load_synth_manifest(synth_dir, label="eating_aireation"):
    manifest_path = os.path.join(synth_dir, "manifest.csv")
    if not os.path.exists(manifest_path):
        print(f"[aviso] no encontre {manifest_path}; corre augment_mix.py primero "
              "si quieres incluir datos sinteticos en el split.")
        return []
    rows = []
    with open(manifest_path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append({
                "file": r["file"], "label": label, "hydrophone": r["hydrophone"],
                "session": "synthetic", "source": "synthetic",
            })
    return rows


def split_by_session(rows, val_frac=0.15, test_frac=0.15, seed=RANDOM_SEED):
    """Split estandar por sesion (para clases con suficientes datos reales)."""
    rng = random.Random(seed)
    sessions = sorted(set(r["session"] for r in rows))
    rng.shuffle(sessions)

    n = len(sessions)
    n_test = max(1, int(n * test_frac)) if n > 2 else 0
    n_val = max(1, int(n * val_frac)) if n > 2 else 0

    test_sessions = set(sessions[:n_test])
    val_sessions = set(sessions[n_test:n_test + n_val])
    train_sessions = set(sessions[n_test + n_val:])

    if not train_sessions:
        print("[aviso] muy pocas sesiones distintas para hacer split por sesion; "
              "todo el dataset se asigna a train. Junta mas dias de grabacion antes de "
              "evaluar seriamente con val/test.")
        return rows, [], []

    train = [r for r in rows if r["session"] in train_sessions]
    val = [r for r in rows if r["session"] in val_sessions]
    test = [r for r in rows if r["session"] in test_sessions]
    return train, val, test


def split_real_eating_aireation_val_test(rows, seed=RANDOM_SEED):
    """Reparte SOLO entre val/test, nunca train. Si solo hay una sesion, toda
    va a val y se avisa (no hay con que armar test todavia)."""
    rng = random.Random(seed)
    sessions = sorted(set(r["session"] for r in rows))
    rng.shuffle(sessions)

    if len(sessions) < 2:
        print(f"[aviso] solo {len(sessions)} sesion(es) real(es) de eating_aireation; "
              "todo va a val, test queda vacio hasta que etiquetes otra sesion distinta.")
        return [], rows, []

    half = max(1, len(sessions) // 2)
    val_sessions = set(sessions[:half])
    test_sessions = set(sessions[half:])
    val = [r for r in rows if r["session"] in val_sessions]
    test = [r for r in rows if r["session"] in test_sessions]
    return [], val, test


def write_csv(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    base_classes = [
        (CLASS_EATING, "eating"),
        (CLASS_REPOSE, "repose"),
        (CLASS_REPOSE_AIREATION, "repose_aireation"),
    ]

    train, val, test = [], [], []

    for folder, label in base_classes:
        rows = build_manifest(ROOT_DIR, folder, label)
        print(f"{label}: {len(rows)} clips reales")
        tr, va, te = split_by_session(rows)
        train += tr
        val += va
        test += te

    real_ea_rows = build_manifest(ROOT_DIR, CLASS_EATING_AIREATION_REAL, "eating_aireation")
    print(f"eating_aireation (real, etiquetado a mano): {len(real_ea_rows)} clips")
    _, va, te = split_real_eating_aireation_val_test(real_ea_rows)
    val += va
    test += te

    synth_rows = load_synth_manifest(SYNTH_OUTPUT_DIR)
    print(f"eating_aireation (sintetico): {len(synth_rows)} clips -> 100% train")
    train += synth_rows

    print(f"\nSplit final -> train={len(train)} val={len(val)} test={len(test)}")

    write_csv(os.path.join(SPLITS_DIR, "train.csv"), train)
    write_csv(os.path.join(SPLITS_DIR, "val.csv"), val)
    write_csv(os.path.join(SPLITS_DIR, "test.csv"), test)
    print(f"CSVs escritos en {SPLITS_DIR}")
