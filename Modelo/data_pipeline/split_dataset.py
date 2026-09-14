"""
Split train/val/test que evita data leakage: agrupa los clips por sesion de
grabacion (fecha extraida del nombre de archivo) antes de dividir, para que
clips de la misma sesion no queden repartidos entre train y test (lo cual
sobreestimaria el desempeno real).

Cada sesion va a UN solo split para todas sus clases, y el reparto es
ESTRATIFICADO: busca que cada clase quede en ~70/15/15 de clips, no que el
15% de las sesiones caiga en test sin mirar su tamano. Ver
assign_sessions_stratified() para el motivo y el algoritmo.

OJO: el reparto se recalcula cada corrida. Agregar o mover sesiones puede
cambiar que sesiones caen en val/test, y entonces las metricas dejan de ser
comparables con la corrida anterior. Se imprime la lista de sesiones por
split; guardala junto con el log de entrenamiento.

Tratamiento de eating_aireation:
  - Los clips SINTETICOS (generados por augment_mix.py) van 100% a train --
    aportan volumen y variedad de SNR/hidrofono que el real por si solo no
    tiene.
  - Los clips REALES de eating_aireation (carpeta CLASS_EATING_AIREATION_REAL,
    los que etiquetes a mano) entran al reparto por sesion junto con las
    otras 3 clases EN CUANTO haya suficientes sesiones distintas (>= 3). Con
    menos sesiones que eso, repartir por sesion completa dejaria val/test en
    cero -- en ese caso se reparte por clip individual como salvavidas
    temporal (con el costo de que clips de la misma sesion puedan quedar en
    train y val a la vez, inflando un poco el numero medido). Etiqueta mas
    sesiones distintas para que esto se corrija solo.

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


SPLIT_FRACS = {"train": 0.70, "val": 0.15, "test": 0.15}


def assign_sessions_stratified(rows, fracs=SPLIT_FRACS, seed=RANDOM_SEED, force_train=()):
    """Asigna cada SESION a un unico split (train/val/test), para todas sus
    clases a la vez, buscando que cada clase quede repartida en ~70/15/15 de
    CLIPS.

    Reemplaza al sorteo anterior, que tenia dos problemas medidos:

      - Sorteaba SESIONES al 15% sin mirar que habia dentro. Una sesion de
        1000 clips de reposo y una de 20 de eating_aireation pesaban igual, y
        el tamano de val/test bailaba de corrida en corrida (val paso de 1557
        a 524 clips al agregar dos sesiones; eating_aireation quedo con 26 en
        val y 115 en test). Con val chico y raro, val_loss es ruido y el
        checkpoint que elige train.py es azar.
      - Sorteaba cada clase POR SEPARADO, asi que un mismo dia podia caer en
        train para repose y en test para eating. Es la misma grabacion, mismo
        estanque, mismo aireador: fuga entre clases.

    Algoritmo (greedy, determinista dada la semilla): sesiones de mayor a
    menor por total de clips (empates rotos por un barajado con la semilla);
    cada una va al split que mas la necesite, midiendo la necesidad como la
    suma, sobre las clases que aporta, del deficit relativo de ese split en
    esa clase. Las sesiones grandes se colocan primero porque son las que
    mas desbalancean; las chicas al final rellenan.

    force_train: sesiones que van SIEMPRE a train, sin entrar al reparto.
    Existe para meter como negativos duros sesiones concretas (ej. forrajeo de
    fondo). OJO: forzar una sesion a train la saca de la evaluacion; deja al
    menos una sesion del mismo fenomeno fuera de la lista, o no habra forma de
    saber si el modelo aprendio el concepto o solo memorizo esas sesiones.

    Devuelve dict sesion -> split.
    """
    force_train = set(force_train)
    clases = sorted(set(r["label"] for r in rows))

    # clips por (sesion, clase) y total por clase
    por_sesion = {}
    total = {c: 0 for c in clases}
    for r in rows:
        por_sesion.setdefault(r["session"], {c: 0 for c in clases})[r["label"]] += 1
        total[r["label"]] += 1

    asignacion = {s: "train" for s in por_sesion if s in force_train}
    libres = [s for s in por_sesion if s not in force_train]

    if len(libres) <= 2:
        print("[aviso] muy pocas sesiones distintas para hacer split por sesion; "
              "todo el dataset se asigna a train. Junta mas dias de grabacion antes de "
              "evaluar seriamente con val/test.")
        return {**asignacion, **{s: "train" for s in libres}}

    rng = random.Random(seed)
    rng.shuffle(libres)
    libres.sort(key=lambda s: -sum(por_sesion[s].values()))  # estable: empates en orden barajado

    actual = {sp: {c: 0 for c in clases} for sp in fracs}

    def necesidad(sp, s):
        n = 0.0
        for c, k in por_sesion[s].items():
            if k and total[c]:
                n += (k / total[c]) * (fracs[sp] - actual[sp][c] / total[c])
        return n

    for s in libres:
        sp = max(fracs, key=lambda sp: necesidad(sp, s))
        asignacion[s] = sp
        for c, k in por_sesion[s].items():
            actual[sp][c] += k

    # Garantia minima: val y test con al menos una sesion (si hay de donde).
    for sp in ("val", "test"):
        if not any(v == sp for v in asignacion.values()):
            candidatas = [s for s in libres if asignacion[s] == "train"]
            if len(candidatas) > 1:
                s = min(candidatas, key=lambda s: sum(por_sesion[s].values()))
                asignacion[s] = sp

    return asignacion


def imprimir_reparto(rows, asignacion):
    """Tabla clips por clase x split, con porcentajes, y sesiones por split."""
    clases = sorted(set(r["label"] for r in rows))
    cuenta = {sp: {c: 0 for c in clases} for sp in SPLIT_FRACS}
    for r in rows:
        cuenta[asignacion[r["session"]]][r["label"]] += 1
    print(f"\n  {'clase':20s}" + "".join(f"{sp:>16s}" for sp in SPLIT_FRACS) + f"{'total':>8s}")
    for c in clases:
        tot = sum(cuenta[sp][c] for sp in SPLIT_FRACS)
        fila = f"  {c:20s}"
        for sp in SPLIT_FRACS:
            k = cuenta[sp][c]
            fila += f"{k:>9d} ({100*k/tot if tot else 0:4.0f}%)"
        print(fila + f"{tot:>8d}")
    for sp in SPLIT_FRACS:
        ses = sorted(s for s, v in asignacion.items() if v == sp)
        print(f"  {sp}: {len(ses)} sesiones -> {', '.join(ses)}")


def split_eating_aireation_by_clip(rows, seed=RANDOM_SEED, force_train=()):
    """Salvavidas para eating_aireation real con muy pocas sesiones (< 3): no
    alcanza para repartir por sesion sin dejar val/test en cero, asi que se
    reparte por CLIP individual. Clips de la misma sesion pueden quedar en
    train y val a la vez (el numero medido queda un poco optimista), pero es
    preferible a no tener NADA de dato real para medir la metrica mas
    importante de este proyecto. Etiqueta mas sesiones para que deje de
    usarse."""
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

    reales = []
    for folder, label in base_classes:
        rows = build_manifest(ROOT_DIR, folder, label)
        print(f"{label}: {len(rows)} clips reales")
        reales += rows

    real_ea_rows = build_manifest(ROOT_DIR, CLASS_EATING_AIREATION_REAL, "eating_aireation")
    print(f"eating_aireation (real, etiquetado a mano): {len(real_ea_rows)} clips")
    forced_seen = {r["session"] for r in reales + real_ea_rows if r["session"] in force_train}

    # eating_aireation real entra al reparto por sesion junto con las demas
    # clases SOLO si tiene sesiones suficientes; si no, salvavidas por clip.
    ea_sessions = set(r["session"] for r in real_ea_rows)
    ea_por_clip = len(ea_sessions) < 3
    if ea_por_clip:
        print(f"[aviso] solo {len(ea_sessions)} sesion(es) real(es) de eating_aireation -- se reparte "
              "por CLIP individual (val/test un poco optimistas). Etiqueta mas sesiones.")
    else:
        reales += real_ea_rows

    asignacion = assign_sessions_stratified(reales, force_train=force_train)
    train = [r for r in reales if asignacion[r["session"]] == "train"]
    val = [r for r in reales if asignacion[r["session"]] == "val"]
    test = [r for r in reales if asignacion[r["session"]] == "test"]
    imprimir_reparto(reales, asignacion)

    if ea_por_clip:
        tr, va, te = split_eating_aireation_by_clip(real_ea_rows, force_train=force_train)
        train += tr
        val += va
        test += te
        print(f"  eating_aireation por clip -> train={len(tr)} val={len(va)} test={len(te)}")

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
