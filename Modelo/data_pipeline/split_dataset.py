"""
Split train/val/test que evita data leakage: agrupa los clips por sesion de
grabacion (fecha extraida del nombre de archivo) antes de dividir, para que
clips de la misma sesion no queden repartidos entre train y test (lo cual
sobreestimaria el desempeno real).

Tratamiento de eating_aireation:
  - Los clips SINTETICOS (generados por augment_mix.py) van 100% a train --
    aportan volumen y variedad de SNR/hidrofono que el real por si solo no
    tiene.
  - Los clips REALES de eating_aireation (carpeta CLASS_EATING_AIREATION_REAL,
    los que etiquetes a mano) se reparten en train/val/test igual que las
    otras 3 clases (por sesion, sin leakage) EN CUANTO haya suficientes
    sesiones distintas (>= 3). Con menos sesiones que eso, repartir por
    sesion completa dejaria val/test en cero -- en ese caso se reparte por
    clip individual como salvavidas temporal (con el costo de que clips de
    la misma sesion puedan quedar en train y val a la vez, inflando un poco
    el numero medido). Etiqueta mas sesiones distintas para que esto se
    corrija solo.

Asume nombres de archivo con fecha tipo "..._03_08_2026 14_21_10 - 14_21_40.wav".
Si tu convencion de nombres es distinta, ajusta `session_key_from_path`.

--force-train-sessions:
  Manda sesiones concretas siempre a train, fuera del sorteo. Se agrego porque las
  sesiones con forrajeo de fondo alto (camaron masticando sin que se haya lanzado
  alimento; ej. 12_06_2026 con pct_active_10 en 5.43, al nivel de la clase eating)
  caian todas en val/test. El modelo nunca las veia entrenando, asi que no tenia
  como aprender que masticacion de fondo NO es senal de alimentar -- y fallaba en
  95 de 96 clips de esa sesion.

      python data_pipeline/split_dataset.py --force-train-sessions 12_06_2026,10_06_2026

  Deja siempre alguna sesion del mismo fenomeno FUERA de la lista, como prueba
  retenida. Si no, el error desaparece de las metricas solo porque quitaste los
  casos dificiles de la evaluacion, y no hay como distinguir eso de haber aprendido.
"""
import os
import sys
import re
import csv
import random
import argparse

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


def split_by_session(rows, val_frac=0.15, test_frac=0.15, seed=RANDOM_SEED, force_train=()):
    """Split estandar por sesion (para clases con suficientes datos reales).

    force_train: sesiones que van SIEMPRE a train, sin entrar al sorteo. Existe
    para meter como negativos duros las sesiones con forrajeo de fondo alto (el
    camaron mastica sin que se haya lanzado alimento). Hoy esas sesiones caen en
    val/test, asi que el modelo nunca las ve durante el entrenamiento y no tiene
    forma de aprender que masticacion de fondo NO es senal de alimentar.

    Se sacan del sorteo ANTES de barajar, asi que val_frac/test_frac siguen
    aplicando sobre las sesiones restantes y val/test conservan su tamano
    proporcional. Se aplica a cualquier clase: una sesion forzada va a train
    completa, venga de la carpeta que venga (ej. 13_06_2026 tiene clips en
    ultramix_repose y tambien en ultramix_eating/large_shrimp).

    OJO: forzar una sesion a train la saca de la evaluacion. Deja al menos una
    sesion del mismo fenomeno FUERA de force_train, o no habra forma de saber si
    el modelo aprendio el concepto o solo memorizo las sesiones que le diste.
    """
    force_train = set(force_train)
    forced = [r for r in rows if r["session"] in force_train]
    rows = [r for r in rows if r["session"] not in force_train]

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
        return rows + forced, [], []

    train = [r for r in rows if r["session"] in train_sessions]
    val = [r for r in rows if r["session"] in val_sessions]
    test = [r for r in rows if r["session"] in test_sessions]
    return train + forced, val, test


def split_real_eating_aireation(rows, seed=RANDOM_SEED, min_sessions_for_session_split=3,
                                force_train=()):
    """Reparte eating_aireation real en train/val/test. Con suficientes
    sesiones distintas (>= min_sessions_for_session_split), usa el mismo
    split_by_session que las otras clases (sin leakage). Con muy pocas
    sesiones, no alcanza para repartir por sesion sin dejar val/test en
    cero -- ahi se reparte por CLIP individual en vez de por sesion: hay
    riesgo de que clips de la misma sesion queden en train y val a la vez
    (el numero de val/test quedaria un poco optimista), pero es preferible
    a no tener NADA de dato real para medir la metrica mas importante de
    este proyecto."""
    sessions = sorted(set(r["session"] for r in rows))
    if len(sessions) >= min_sessions_for_session_split:
        return split_by_session(rows, seed=seed, force_train=force_train)

    print(f"[aviso] solo {len(sessions)} sesion(es) real(es) de eating_aireation -- no alcanza "
          "para repartir por sesion sin dejar val/test en cero. Se reparte por CLIP individual "
          "en vez de por sesion (val/test pueden quedar un poco optimistas). Etiqueta mas "
          "sesiones distintas para que esto se corrija solo.")
    force_train = set(force_train)
    forced = [r for r in rows if r["session"] in force_train]
    rng = random.Random(seed)
    shuffled = [r for r in rows if r["session"] not in force_train]
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_test = max(1, int(n * 0.15))
    n_val = max(1, int(n * 0.15))
    test = shuffled[:n_test]
    val = shuffled[n_test:n_test + n_val]
    train = shuffled[n_test + n_val:] + forced
    return train, val, test


def write_csv(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-train-sessions", default="",
                    help="sesiones (separadas por coma, ej. 12_06_2026,10_06_2026) que van "
                         "SIEMPRE a train en vez de entrar al sorteo. Sin default: hay que "
                         "nombrarlas a proposito. Deja fuera al menos una sesion del mismo "
                         "fenomeno para poder medir si el modelo aprendio.")
    args = ap.parse_args()

    force_train = {s.strip() for s in args.force_train_sessions.split(",") if s.strip()}
    if force_train:
        print(f"Sesiones forzadas a train (fuera del sorteo): {', '.join(sorted(force_train))}\n")

    base_classes = [
        (CLASS_EATING, "eating"),
        (CLASS_REPOSE, "repose"),
        (CLASS_REPOSE_AIREATION, "repose_aireation"),
    ]

    train, val, test = [], [], []
    forced_seen = set()

    for folder, label in base_classes:
        rows = build_manifest(ROOT_DIR, folder, label)
        print(f"{label}: {len(rows)} clips reales")
        forced_seen |= {r["session"] for r in rows if r["session"] in force_train}
        tr, va, te = split_by_session(rows, force_train=force_train)
        train += tr
        val += va
        test += te

    real_ea_rows = build_manifest(ROOT_DIR, CLASS_EATING_AIREATION_REAL, "eating_aireation")
    print(f"eating_aireation (real, etiquetado a mano): {len(real_ea_rows)} clips")
    forced_seen |= {r["session"] for r in real_ea_rows if r["session"] in force_train}
    tr, va, te = split_real_eating_aireation(real_ea_rows, force_train=force_train)
    train += tr
    val += va
    test += te
    print(f"  -> train={len(tr)} val={len(va)} test={len(te)}")

    synth_rows = load_synth_manifest(SYNTH_OUTPUT_DIR)
    print(f"eating_aireation (sintetico): {len(synth_rows)} clips -> 100% train")
    train += synth_rows

    # Un nombre de sesion mal escrito no da error, simplemente no filtra nada y el
    # split sale identico al de siempre sin que se note. Avisar explicitamente.
    no_encontradas = force_train - forced_seen
    if no_encontradas:
        print(f"\n[AVISO] estas sesiones de --force-train-sessions no aparecen en NINGUN "
              f"clip del dataset: {', '.join(sorted(no_encontradas))}")
        print("        revisa que la fecha este escrita como en los nombres de archivo "
              "(ej. 12_06_2026); tal como esta, no tuvieron ningun efecto.")

    print(f"\nSplit final -> train={len(train)} val={len(val)} test={len(test)}")

    write_csv(os.path.join(SPLITS_DIR, "train.csv"), train)
    write_csv(os.path.join(SPLITS_DIR, "val.csv"), val)
    write_csv(os.path.join(SPLITS_DIR, "test.csv"), test)
    print(f"CSVs escritos en {SPLITS_DIR}")
