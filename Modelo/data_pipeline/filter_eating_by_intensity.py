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
vs [False]), nunca mezclados.

baby_shrimp se EXCLUYE del filtro (nunca se toca, se queda igual): las anclas
de la escala se calibraron con camaron de tamano normal, y aplicarselas a
camaron pequeno (que mastica mas debil por naturaleza) descartaria eating real
solo por ser de un animal mas chico. Ver is_baby_shrimp() en audio_io.py.

--sessions (opcional pero RECOMENDADO): acota el filtro a fechas concretas, en
vez de correrlo sobre todo el dataset. Se agrego tras encontrar, con
diagnose_filter_by_session.py, que el % que pasa el filtro varia muchisimo por
sesion (0% en varias de febrero, 68-75% en junio) y que ni siquiera el usuario,
escuchando, esta 100% seguro del eating en las sesiones mas debiles/ambiguas
(camaron chico, dificil de distinguir a oido). Insistir en auditar esas
sesiones con un indice acustico no tiene sentido si ni el oido humano puede.
Mejor acotar el filtro a las sesiones donde el eating es CLARO y reconocible
(tipicamente las mas recientes/con camaron mas grande) y dejar las demas
intactas, confiando en la etiqueta original en vez de en el indice.

Sin --sessions, el filtro corre sobre TODO el dataset -- ya no es el default
recomendado tras lo encontrado, pero se deja disponible.

SALVAGUARDA (importante, agregada tras un error real): intensidad_pct depende
de ratio_db, que es un COCIENTE entre bandas -- si algo ajeno a la masticacion
contamina REFERENCE_BAND_HZ (ej. un tono de equipo en ~1.6kHz), ratio_db se
hunde aunque haya clicks de masticacion reales, regulares y bien distribuidos.
Caso real que lo confirmo: 44test_03_08_2026 15_22_10 (eating confirmado por
el usuario, escuchando) media 0% de intensidad por ratio_db, pero tenia 369
clicks discretos a 16.1/s con la MISMA regularidad que un clip de referencia
confirmado -- indistinguible de eating real en esa metrica.

Por eso un clip que falla el filtro de intensidad_pct NO se mueve directo: se
compara su click_rate_hz contra la MEDIANA de click_rate_hz de los clips que SI
pasaron el filtro en esa misma clase (referencia auto-calibrada del propio lote,
no un numero inventado). Si su tasa de clicks es comparable a la de un eating
confirmado, se marca SOSPECHOSO y se deja intacto para revision manual --
nunca se mueve solo por ratio_db bajo.

Por defecto es DRY-RUN. Con --apply MUEVE (no copia) los clips debiles NO
sospechosos a una carpeta hermana fuera del arbol de la clase (ej.
ultramix_eating_weak_intensity), para que list_class_wavs() dejen de verlos
sin borrar nada. Deja un CSV con todo lo movido para poder revertirlo, y otro
CSV aparte con los sospechosos para que los revises a mano (--out-sospechosos).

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

import numpy as np

from config import (
    ROOT_DIR, CLASS_EATING, CLASS_EATING_AIREATION_REAL, INTENSITY_RELAUNCH_PCT,
)
from audio_io import list_class_wavs, try_load_wav, is_baby_shrimp, session_key_from_path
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
    ap.add_argument("--sospecha-margen", type=float, default=0.7,
                     help="un clip debil se marca SOSPECHOSO (no se mueve) si su click_rate_hz "
                          "es >= este factor por la mediana de click_rate_hz de los clips que SI "
                          "pasaron el filtro en la misma clase (default 0.7 = 70%%)")
    ap.add_argument("--apply", action="store_true", help="mueve de verdad (por defecto es dry-run)")
    ap.add_argument("--force", action="store_true",
                     help="salta la salvaguarda que detiene --apply si se moveria mas del 30%% de "
                          "una clase (ver mensaje [DETENIDO]). Solo usar tras confirmar con "
                          "diagnose_filter_by_session.py que el rechazo no es por sesion/fecha.")
    ap.add_argument("--sessions", default=None,
                     help="fechas separadas por coma (ej. 12_06_2026,13_06_2026) a las que acotar "
                          "el filtro. RECOMENDADO: usa solo sesiones donde el eating es claro y "
                          "reconocible (ver docstring). Sin esto, corre sobre TODO el dataset.")
    args = ap.parse_args()
    min_pct = args.min_pct if args.min_pct is not None else INTENSITY_RELAUNCH_PCT
    sesiones = {s.strip() for s in args.sessions.split(",") if s.strip()} if args.sessions else None

    if sesiones:
        print(f"Acotado a {len(sesiones)} sesion(es): {', '.join(sorted(sesiones))}")
    else:
        print("[AVISO] sin --sessions: corriendo sobre TODO el dataset, incluidas sesiones donde ya "
              "sabemos que el indice no es confiable (ver diagnose_filter_by_session.py). Considera "
              "acotar con --sessions a las fechas con eating claro.")
    print(f"Umbral de 'eating considerable': intensidad >= {min_pct}%")
    print(f"Salvaguarda: debil con click_rate_hz >= {args.sospecha_margen*100:.0f}% de la mediana "
          f"de los que pasan -> SOSPECHOSO, no se mueve\n")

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
                pct = intensidad_pct(m, aireador_on=aire)
                fila = (p, pct, m["click_rate_hz"])
                (debiles if pct < min_pct else fuertes).append(fila)
            if i % step == 0 or i == len(candidatos):
                print(f"    [{i}/{len(candidatos)}] {100*i/len(candidatos):.0f}%")

        mediana_fuerte_rate = float(np.median([f[2] for f in fuertes])) if fuertes else 0.0
        umbral_sospecha = mediana_fuerte_rate * args.sospecha_margen

        sospechosos = [f for f in debiles if f[2] >= umbral_sospecha]
        a_mover = [f for f in debiles if f[2] < umbral_sospecha]

        print(f"  Mediana de click_rate_hz entre los que pasan: {mediana_fuerte_rate:.2f}/s "
              f"(umbral de sospecha: {umbral_sospecha:.2f}/s)")
        print(f"  Resultado: {len(fuertes)} pasan, {len(debiles)} fallan intensidad_pct -- "
              f"de esos, {len(sospechosos)} son SOSPECHOSOS (muchos clicks, no se mueven) "
              f"y {len(a_mover)} se moverian de verdad")
        if sospechosos:
            print(f"  SOSPECHOSOS (revisar a mano, quedan donde estan):")
            for p, pct, cr in sorted(sospechosos, key=lambda r: -r[2])[:10]:
                print(f"    intensidad={pct:5.1f}%  click_rate={cr:5.2f}/s  {os.path.basename(p)}")
        if a_mover:
            print(f"  Los 10 mas debiles que SI se moverian:")
            for p, pct, cr in sorted(a_mover, key=lambda r: r[1])[:10]:
                print(f"    intensidad={pct:5.1f}%  click_rate={cr:5.2f}/s  {os.path.basename(p)}")
        print()
        resumen.append((clase, aire, a_mover, sospechosos, excluidos_baby, len(todos)))

    if not args.apply:
        print("[DRY-RUN] nada se movio. Si el resultado se ve razonable, repite con --apply.")
        print("Los SOSPECHOSOS nunca se mueven automaticamente -- escuchalos antes de decidir.")
        return

    # SALVAGUARDA: si el filtro rechaza una fraccion enorme de una clase, lo mas
    # probable NO es que el dataset este mal etiquetado -- es que la escala de
    # intensidad (calibrada con muy pocas sesiones) no generaliza a las demas
    # sesiones/fechas del dataset (gain de grabacion distinto, etc). Confirmado
    # en la practica: una corrida real rechazo 90% de eating (OFF) por
    # intensidad_pct, y los clips de ejemplo que el usuario confirmo como
    # eating real dieron RMS ~15dB mas fuerte que la sesion usada para
    # calibrar las anclas. Aplicar el filtro a ciegas ahi habria destruido la
    # clase eating del dataset.
    if not args.force:
        for clase, aire, a_mover, sospechosos, excluidos_baby, n_total in resumen:
            n_candidatos = n_total - excluidos_baby
            if n_candidatos == 0 or not a_mover:
                continue
            frac_movida = len(a_mover) / n_candidatos
            if frac_movida > 0.30:
                print(f"[DETENIDO] {clase}: esto moveria {len(a_mover)} de {n_candidatos} clips "
                      f"({frac_movida*100:.0f}%). No se aplico nada.")
                print("Una fraccion asi de alta normalmente significa que la escala de intensidad no")
                print("generaliza a estas sesiones (corre diagnose_filter_by_session.py para")
                print("confirmarlo), no que el dataset este mal etiquetado. Revisa eso antes de")
                print("forzar con --force.")
                return

    log_rows, sosp_rows = [], []
    for clase, aire, a_mover, sospechosos, _, _ in resumen:
        for p, pct, cr in sospechosos:
            sosp_rows.append({"archivo": p, "clase": clase, "intensidad_pct": f"{pct:.1f}", "click_rate_hz": f"{cr:.2f}"})
        if not a_mover:
            continue
        destino_dir = os.path.join(ROOT_DIR, clase + "_weak_intensity")
        os.makedirs(destino_dir, exist_ok=True)
        print(f"[APLICANDO] moviendo {len(a_mover)} clips de {clase} a {destino_dir}")
        for p, pct, cr in a_mover:
            destino = os.path.join(destino_dir, os.path.basename(p))
            shutil.move(p, destino)
            log_rows.append({"origen": p, "destino": destino, "clase": clase,
                              "intensidad_pct": f"{pct:.1f}", "click_rate_hz": f"{cr:.2f}"})

    splits_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "splits")
    os.makedirs(splits_dir, exist_ok=True)
    if log_rows:
        log_path = os.path.join(splits_dir, "filtro_eating_debil.csv")
        with open(log_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["origen", "destino", "clase", "intensidad_pct", "click_rate_hz"])
            w.writeheader()
            w.writerows(log_rows)
        print(f"\nLog de {len(log_rows)} clips movidos: {log_path}")
        print("(para revertir: mover 'destino' de vuelta a 'origen' con ese CSV)")
    if sosp_rows:
        sosp_path = os.path.join(splits_dir, "filtro_eating_sospechosos.csv")
        with open(sosp_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["archivo", "clase", "intensidad_pct", "click_rate_hz"])
            w.writeheader()
            w.writerows(sosp_rows)
        print(f"Lista de {len(sosp_rows)} sospechosos (no se movieron) para revisar a mano: {sosp_path}")

    print("\nSiguiente paso: python data_pipeline/split_dataset.py, luego reentrenar.")


if __name__ == "__main__":
    main()
