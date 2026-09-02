"""
Filtra las clases eating/eating_aireation ANTES de entrenar: saca del
entrenamiento los clips que, segun el indice de intensidad, no llegan a ser
"eating considerable" -- aunque esten etiquetados como eating.

POR QUE UN FILTRO Y NO SOLO SUMAR LAS DOS TANDAS:

label_full_cycle.py suma ~40 clips nuevos de las dos tandas completas -- frente
a miles de clips ya existentes en ultramix_eating/ultramix_eating_aireation_real,
es insignificante. Este script ataca el mismo problema desde el otro lado: en
vez de agregar poca data nueva, LIMPIA la data grande que ya existe.

CRITERIO: hay_eating() de feeding_intensity.py -- ratio_db Y click_rate_hz por
encima de los umbrales en INTENSITY_THRESHOLDS (config.py). NO usa
intensidad_pct/INTENSITY_RELAUNCH_PCT (version anterior de este script): esa
escala se calibro con UNA sola tanda completa y no generalizaba -- una corrida
real rechazo el 90% de 'eating' (OFF), incluyendo clips que el usuario
confirmo como eating real y claro. Investigado a fondo, el problema tenia dos
causas (ver commits "click_rate_hz..." y el comentario de INTENSITY_THRESHOLDS
en config.py):
  1. ratio_db (cociente entre bandas) se rompe si algo ajeno contamina
     REFERENCE_BAND_HZ (tono de equipo) o si el camaron es grande (mas energia
     baja natural).
  2. click_rate_hz no tiene ese problema (nunca mira la banda de referencia) y
     ademas generaliza mucho mejor: validado con separacion train/test real
     (validate_index_holdout.py --m2 click_rate_hz), da FP=0.4%/0.0%
     (OFF/ON) en TEST, contra FP=9.6%/0.2% con la combinacion anterior.

REGIMEN-DEPENDIENTE A PROPOSITO: 'eating' (aireador OFF) y 'eating_aireation'
(aireador ON) usan cada uno su propio par de umbrales (INTENSITY_THRESHOLDS),
nunca mezclados.

baby_shrimp se EXCLUYE del filtro (nunca se toca, se queda igual): los
umbrales se calibraron con camaron de tamano normal, y aplicarselos a camaron
pequeno (que mastica mas debil por naturaleza) descartaria eating real solo
por ser de un animal mas chico. Ver is_baby_shrimp() en audio_io.py.

--sessions (opcional pero RECOMENDADO): acota el filtro a fechas concretas.
Aun con click_rate_hz (mucho mas robusto que ratio_db solo), sigue siendo
razonable enfocarse en sesiones donde el eating es claro y reconocible --
si ni el usuario, escuchando, esta seguro en una sesion ambigua, no tiene
sentido pedirle a un indice acustico que la audite. Sin --sessions, corre
sobre todo el dataset.

Por defecto es DRY-RUN. Con --apply MUEVE (no copia) los clips que no pasan a
una carpeta hermana fuera del arbol de la clase (ej.
ultramix_eating_weak_intensity), para que list_class_wavs() dejen de verlos
sin borrar nada. Deja un CSV con todo lo movido para poder revertirlo.

Uso (desde la raiz del repo):
    python data_pipeline/filter_eating_by_intensity.py
    python data_pipeline/filter_eating_by_intensity.py --sessions 12_06_2026,13_06_2026
    python data_pipeline/filter_eating_by_intensity.py --sessions 12_06_2026,13_06_2026 --apply
"""
import os
import sys
import csv
import shutil
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from config import ROOT_DIR, CLASS_EATING, CLASS_EATING_AIREATION_REAL
from audio_io import list_class_wavs, try_load_wav, is_baby_shrimp, session_key_from_path
from feeding_intensity import intensity_from_array, hay_eating

REGIMENES = [
    (CLASS_EATING, False, "aireador OFF"),
    (CLASS_EATING_AIREATION_REAL, True, "aireador ON"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="mueve de verdad (por defecto es dry-run)")
    ap.add_argument("--force", action="store_true",
                     help="salta la salvaguarda que detiene --apply si se moveria mas del 30%% de "
                          "una clase. Solo usar tras confirmar con diagnose_filter_by_session.py "
                          "que el rechazo no es por sesion/fecha.")
    ap.add_argument("--sessions", default=None,
                     help="fechas separadas por coma (ej. 12_06_2026,13_06_2026) a las que acotar "
                          "el filtro. RECOMENDADO: usa sesiones donde el eating es claro y "
                          "reconocible. Sin esto, corre sobre TODO el dataset.")
    args = ap.parse_args()
    sesiones = {s.strip() for s in args.sessions.split(",") if s.strip()} if args.sessions else None

    if sesiones:
        print(f"Acotado a {len(sesiones)} sesion(es): {', '.join(sorted(sesiones))}")
    else:
        print("[AVISO] sin --sessions: corriendo sobre TODO el dataset. Considera acotar con "
              "--sessions a las fechas con eating claro (ver diagnose_filter_by_session.py).")
    print("Criterio: hay_eating() -- ratio_db Y click_rate_hz por encima de INTENSITY_THRESHOLDS "
          "(validado con holdout train/test real, ver config.py)\n")

    resumen = []
    for clase, aire, nombre_regimen in REGIMENES:
        todos = list_class_wavs(ROOT_DIR, clase)
        candidatos = [p for p in todos if not is_baby_shrimp(p)]
        excluidos_baby = len(todos) - len(candidatos)
        if sesiones is not None:
            antes = len(candidatos)
            candidatos = [p for p in candidatos if session_key_from_path(p) in sesiones]
            print(f"--- {clase} ({nombre_regimen}) ---")
            print(f"  {len(todos)} clips totales, {excluidos_baby} de baby_shrimp (excluidos), "
                  f"{antes - len(candidatos)} fuera de --sessions (excluidos, se quedan como estan)")
        else:
            print(f"--- {clase} ({nombre_regimen}) ---")
            print(f"  {len(todos)} clips totales, {excluidos_baby} de baby_shrimp (se excluyen del filtro, no se tocan)")
        print(f"  midiendo {len(candidatos)} clips...")

        step = max(1, len(candidatos) // 10)
        debiles, fuertes = [], []
        for i, p in enumerate(candidatos, start=1):
            x, sr = try_load_wav(p)
            if x is not None:
                m = intensity_from_array(x, sr)
                fila = (p, m["ratio_db"], m["click_rate_hz"])
                (fuertes if hay_eating(m, aireador_on=aire) else debiles).append(fila)
            if i % step == 0 or i == len(candidatos):
                print(f"    [{i}/{len(candidatos)}] {100*i/len(candidatos):.0f}%")

        print(f"  Resultado: {len(fuertes)} pasan (eating considerable), "
              f"{len(debiles)} NO pasan ({100*len(debiles)/max(1,len(candidatos)):.1f}%)")
        if debiles:
            print(f"  Los 10 mas debiles:")
            for p, rd, cr in sorted(debiles, key=lambda r: r[2])[:10]:
                print(f"    ratio_db={rd:6.2f}  click_rate={cr:5.2f}/s  {os.path.basename(p)}")
        print()
        resumen.append((clase, aire, debiles, excluidos_baby, len(todos)))

    if not args.apply:
        print("[DRY-RUN] nada se movio. Si el resultado se ve razonable, repite con --apply.")
        return

    # SALVAGUARDA: si el filtro rechaza una fraccion enorme de una clase, lo mas
    # probable NO es que el dataset este mal etiquetado -- es que el indice no
    # generaliza a esas sesiones (mismo problema que ya rompio la version
    # anterior de este script con intensidad_pct). Confirmar con
    # diagnose_filter_by_session.py antes de forzar.
    if not args.force:
        for clase, aire, debiles, excluidos_baby, n_total in resumen:
            n_candidatos = n_total - excluidos_baby
            if n_candidatos == 0 or not debiles:
                continue
            frac = len(debiles) / n_candidatos
            if frac > 0.30:
                print(f"[DETENIDO] {clase}: esto moveria {len(debiles)} de {n_candidatos} clips "
                      f"({frac*100:.0f}%). No se aplico nada.")
                print("Corre diagnose_filter_by_session.py para confirmar si es por sesion/fecha")
                print("antes de forzar con --force.")
                return

    log_rows = []
    for clase, aire, debiles, _, _ in resumen:
        if not debiles:
            continue
        destino_dir = os.path.join(ROOT_DIR, clase + "_weak_intensity")
        os.makedirs(destino_dir, exist_ok=True)
        print(f"[APLICANDO] moviendo {len(debiles)} clips de {clase} a {destino_dir}")
        for p, rd, cr in debiles:
            destino = os.path.join(destino_dir, os.path.basename(p))
            shutil.move(p, destino)
            log_rows.append({"origen": p, "destino": destino, "clase": clase,
                              "ratio_db": f"{rd:.2f}", "click_rate_hz": f"{cr:.2f}"})

    if log_rows:
        splits_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "splits")
        os.makedirs(splits_dir, exist_ok=True)
        log_path = os.path.join(splits_dir, "filtro_eating_debil.csv")
        with open(log_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["origen", "destino", "clase", "ratio_db", "click_rate_hz"])
            w.writeheader()
            w.writerows(log_rows)
        print(f"\nLog de {len(log_rows)} clips movidos: {log_path}")
        print("(para revertir: mover 'destino' de vuelta a 'origen' con ese CSV)")

    print("\nSiguiente paso: python data_pipeline/split_dataset.py, luego reentrenar.")


if __name__ == "__main__":
    main()
