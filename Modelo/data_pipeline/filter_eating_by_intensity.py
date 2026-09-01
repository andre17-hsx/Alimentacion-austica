"""
Filtra las clases eating/eating_aireation ANTES de entrenar: saca del
entrenamiento los clips que, segun el indice de intensidad ya calibrado, no
llegan a ser "eating considerable" -- aunque esten etiquetados como eating.

POR QUE UN FILTRO Y NO SOLO SUMAR LAS DOS TANDAS:

label_full_cycle.py suma ~40 clips nuevos de las dos tandas completas -- frente
a miles de clips ya existentes en ultramix_eating/ultramix_eating_aireation_real,
es insignificante. Este script ataca el mismo problema desde el otro lado: en
vez de agregar poca data nueva, LIMPIA la data grande que ya existe.

La curacion original solo debia meter en 'eating' el tramo 100% (ver docstring
de trace_feeding_session.py), pero etiquetar miles de clips a mano es
propenso a error -- ya encontramos antes sesiones enteras mal etiquetadas
(relabel_repose_to_baby_eating.py). Es razonable esperar que la clase eating
tenga tambien algunos clips mas debiles de lo que deberia (grabados ya en la
cola de la masticacion, o de camaron pequeno fuera de baby_shrimp). Este script
los encuentra y los saca, usando la MISMA vara ya calibrada contra el juicio
real del usuario en los dos ciclos completos (INTENSITY_RELAUNCH_PCT).

REGIMEN-DEPENDIENTE A PROPOSITO: 'eating' (aireador OFF) y 'eating_aireation'
(aireador ON) NO suenan igual -- ya lo medimos: Spearman -0.961 vs -0.332,
rampa gradual vs. plana-y-salto (ver config.py). Por eso cada clase se filtra
con las anclas y el umbral de SU PROPIO regimen (INTENSITY_SCALE_ANCHORS[True]
vs [False]), nunca mezclados. El resultado es que lo que sobrevive el filtro en
cada clase es justamente la firma acustica de "comer con fuerza" de ESE
regimen -- que es lo que el usuario pidio poder distinguir.

baby_shrimp se EXCLUYE del filtro (nunca se toca, se queda igual): las anclas
de la escala se calibraron con camaron de tamano normal en los dos ciclos
completos, y aplicarselas a camaron pequeno (que mastica mas debil por
naturaleza, no por estar en declive) descartaria eating real solo por ser de
un animal mas chico. Ver is_baby_shrimp() en audio_io.py.

COMO FILTRA: intensidad_pct(m, aireador_on) para cada clip real (no sintetico,
no baby_shrimp) de la clase. Si cae por debajo de --min-pct (default
INTENSITY_RELAUNCH_PCT, el mismo umbral ya calibrado contra el punto de
relanzamiento real del usuario), se marca como debil.

Por defecto es DRY-RUN. Con --apply MUEVE (no copia) los clips debiles a una
carpeta hermana fuera del arbol de la clase (ej. ultramix_eating_weak_intensity),
para que list_class_wavs() dejen de verlos sin borrar nada. Deja un CSV con todo
lo movido para poder revertirlo.

Uso (desde la raiz del repo):
    python data_pipeline/filter_eating_by_intensity.py
    python data_pipeline/filter_eating_by_intensity.py --min-pct 25
    python data_pipeline/filter_eating_by_intensity.py --apply
"""
import os
import sys
import csv
import shutil
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from config import (
    ROOT_DIR, CLASS_EATING, CLASS_EATING_AIREATION_REAL, INTENSITY_RELAUNCH_PCT,
)
from audio_io import list_class_wavs, try_load_wav, is_baby_shrimp
from feeding_intensity import intensity_from_array, intensidad_pct

REGIMENES = [
    (CLASS_EATING, False, "aireador OFF"),
    (CLASS_EATING_AIREATION_REAL, True, "aireador ON"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-pct", type=float, default=None,
                     help=f"intensidad minima (0-100) para conservar un clip como eating "
                          f"(default: INTENSITY_RELAUNCH_PCT = {INTENSITY_RELAUNCH_PCT})")
    ap.add_argument("--apply", action="store_true", help="mueve de verdad (por defecto es dry-run)")
    args = ap.parse_args()
    min_pct = args.min_pct if args.min_pct is not None else INTENSITY_RELAUNCH_PCT

    print(f"Umbral de 'eating considerable': intensidad >= {min_pct}%\n")

    resumen = []
    for clase, aire, nombre_regimen in REGIMENES:
        todos = list_class_wavs(ROOT_DIR, clase)
        candidatos = [p for p in todos if not is_baby_shrimp(p)]
        excluidos_baby = len(todos) - len(candidatos)
        print(f"--- {clase} ({nombre_regimen}) ---")
        print(f"  {len(todos)} clips totales, {excluidos_baby} de baby_shrimp (se excluyen del filtro, no se tocan)")
        print(f"  midiendo {len(candidatos)} clips...")

        step = max(1, len(candidatos) // 10)
        debiles, fuertes = [], []
        for i, p in enumerate(candidatos, start=1):
            x, sr = try_load_wav(p)
            if x is not None:
                m = intensity_from_array(x, sr)
                pct = intensidad_pct(m, aireador_on=aire)
                (debiles if pct < min_pct else fuertes).append((p, pct))
            if i % step == 0 or i == len(candidatos):
                print(f"    [{i}/{len(candidatos)}] {100*i/len(candidatos):.0f}%")

        print(f"  Resultado: {len(fuertes)} pasan el filtro (eating considerable), "
              f"{len(debiles)} NO pasan ({100*len(debiles)/max(1,len(candidatos)):.1f}%)")
        if debiles:
            peores = sorted(debiles, key=lambda r: r[1])[:10]
            print(f"  Los 10 mas debiles:")
            for p, pct in peores:
                print(f"    {pct:5.1f}%  {os.path.basename(p)}")
        print()
        resumen.append((clase, aire, debiles, excluidos_baby, len(todos)))

    if not args.apply:
        print("[DRY-RUN] nada se movio. Si el resultado se ve razonable, repite con --apply.")
        return

    log_rows = []
    for clase, aire, debiles, _, _ in resumen:
        if not debiles:
            continue
        destino_dir = os.path.join(ROOT_DIR, clase + "_weak_intensity")
        os.makedirs(destino_dir, exist_ok=True)
        print(f"[APLICANDO] moviendo {len(debiles)} clips de {clase} a {destino_dir}")
        for p, pct in debiles:
            destino = os.path.join(destino_dir, os.path.basename(p))
            shutil.move(p, destino)
            log_rows.append({"origen": p, "destino": destino, "clase": clase, "intensidad_pct": f"{pct:.1f}"})

    if log_rows:
        log_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "splits", "filtro_eating_debil.csv")
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["origen", "destino", "clase", "intensidad_pct"])
            w.writeheader()
            w.writerows(log_rows)
        print(f"\nLog de {len(log_rows)} clips movidos: {log_path}")
        print("(para revertir: mover 'destino' de vuelta a 'origen' con ese CSV)")

    print("\nSiguiente paso: python data_pipeline/split_dataset.py, luego reentrenar.")


if __name__ == "__main__":
    main()
