"""
Auditoria de la clase REPOSE: cuantos clips tienen masticacion audible y por
tanto estan mal etiquetados.

SOLO LECTURA. No mueve, no borra, no modifica nada. Es el paso previo a decidir
si correr relabel_repose_to_baby_eating.py y con que vara.

Contexto (ver docs/hallazgos.md, entrada del 2026-09-01): por definicion del
proyecto, el forrajeo cuenta como `eating`. El modelo debe reconocer masticacion
este o no dentro del horario de alimentacion. Eso implica que `repose` ahora
significa SILENCIO REAL, y cualquier clip de reposo con masticacion audible esta
mal etiquetado -- en junio y en cualquier otra fecha.

Diferencias deliberadas con relabel_repose_to_baby_eating.py:

  1. SIN filtro de horario. Aquel script solo miraba clips de 9:00 a 22:59
     porque asumia que fuera de esa ventana "no puede ser eating". Esa premisa
     quedo anulada: la masticacion de madrugada es forrajeo, y el forrajeo es
     eating. Aqui la hora se REPORTA como diagnostico, nunca filtra.

  2. La vara es `pct_active`, no `ratio_db AND pct_active`. Estos clips son
     regimen OFF (sin aireador), y ahi `ratio_db` tiene AUC 0.682 -- apenas
     mejor que una moneda. La calibracion del holdout, buscando el mejor punto
     de operacion, desactivo `ratio_db` por su cuenta y decidio solo con
     `pct_active` (AUC 0.954). `ratio_db` se mide y se reporta, pero no filtra.

  3. Barre VARIAS varas a la vez en lugar de fijar una. La decision de donde
     poner el corte es del responsable del proyecto, y conviene tomarla viendo
     cuantos clips y de que sesiones caen en cada opcion.

Uso (desde la raiz del repo):
    python data_pipeline/audit_repose_chewing.py --limit 800     # sondeo rapido
    python data_pipeline/audit_repose_chewing.py                 # dataset completo
    python data_pipeline/audit_repose_chewing.py --out-csv splits/audit_repose.csv
"""
import os
import re
import sys
import csv
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config/audio_io

import numpy as np

from config import ROOT_DIR, CLASS_REPOSE, CLASS_EATING
from audio_io import (
    list_class_wavs, try_load_wav, session_key_from_path,
    hydrophone_id_from_path, is_baby_shrimp, sample_paths,
)
from feeding_intensity import intensity_from_array

# Percentiles de la clase eating que se prueban como vara. 50 es la mediana (lo
# que usaba el script de relabel); los mas bajos capturan masticacion debil, que
# es justo como suena el forrajeo.
PERCENTILES = [10, 25, 40, 50, 60, 75]

HOUR_RE = re.compile(r"\d{2}_\d{2}_\d{4}\s+(\d{2})_\d{2}_\d{2}")


def hora_from_path(path):
    """Hora de grabacion (0-23) leida del nombre del archivo. None si no matchea.
    Aqui es solo diagnostico: NO se usa para filtrar (ver docstring del modulo)."""
    m = HOUR_RE.search(os.path.basename(path))
    return int(m.group(1)) if m else None


def medir_clase(folder, etiqueta, limit, excluir_baby=False):
    """Mide pct_active y ratio_db de todos los clips de una clase.
    Devuelve lista de dicts con las metricas y los metadatos del clip."""
    paths = list_class_wavs(ROOT_DIR, folder)
    if excluir_baby:
        # La vara debe representar el eating "de pleno derecho": mezclar camaron
        # pequeno la bajaria justo en el rango que estamos tratando de decidir.
        paths = [p for p in paths if not is_baby_shrimp(p)]
    if limit:
        paths = sample_paths(paths, limit)
    total = len(paths)
    if total == 0:
        raise SystemExit(f"No hay clips en {folder}")
    print(f"Midiendo {etiqueta} ({total} clips)...")
    step = max(1, total // 20)
    filas = []
    for i, p in enumerate(paths, start=1):
        x, sr = try_load_wav(p)
        if x is not None:
            m = intensity_from_array(x, sr)
            filas.append(dict(
                file=p,
                sesion=session_key_from_path(p),
                hidrofono=hydrophone_id_from_path(p),
                hora=hora_from_path(p),
                pct_active=m["pct_active"],
                ratio_db=m["ratio_db"],
            ))
        if i % step == 0 or i == total:
            print(f"  [{i}/{total}] {100*i/total:.0f}%")
    return filas


def tabla_distribucion(filas, etiqueta):
    v = np.array([f["pct_active"] for f in filas])
    qs = [5, 10, 25, 50, 75, 90, 95, 99]
    print(f"\n  {etiqueta} (n={len(v)}) -- pct_active por percentil:")
    print("    " + "  ".join(f"p{q}={np.percentile(v, q):6.2f}" for q in qs))
    print(f"    min={v.min():.2f}  max={v.max():.2f}  media={v.mean():.2f}")


def desglose(filas, clave, titulo, top=15):
    """Cuenta cuantos clips marcados hay por sesion / hidrofono / hora."""
    conteo, total = {}, {}
    for f in filas:
        k = f[clave]
        total[k] = total.get(k, 0) + 1
        if f["marcado"]:
            conteo[k] = conteo.get(k, 0) + 1
    if not conteo:
        print(f"\n  {titulo}: ninguno")
        return
    print(f"\n  {titulo}:")
    print(f"    {'valor':>14s} {'marcados':>9s} {'total':>7s} {'%':>7s}")
    orden = sorted(conteo.items(), key=lambda kv: -kv[1])
    for k, n in orden[:top]:
        print(f"    {str(k):>14s} {n:9d} {total[k]:7d} {100.0*n/total[k]:6.1f}%")
    if len(orden) > top:
        print(f"    ... y {len(orden)-top} mas")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                     help="muestra aleatoria de N clips por clase (para sondeos rapidos)")
    ap.add_argument("--limit-reference", type=int, default=None,
                     help="cuantos clips de eating usar para calcular la vara (default: todos)")
    ap.add_argument("--detalle-percentil", type=int, default=50,
                     help="para que vara se imprime el desglose por sesion/hidrofono/hora (default 50)")
    ap.add_argument("--out-csv", default=None,
                     help="guarda las metricas por clip de la clase repose")
    args = ap.parse_args()

    print(f"ROOT_DIR = {ROOT_DIR}")
    print("MODO SOLO LECTURA: no se mueve ni se modifica ningun archivo.\n")

    eating = medir_clase(CLASS_EATING, f"{CLASS_EATING} (referencia, sin baby_shrimp)",
                         args.limit_reference, excluir_baby=True)
    repose = medir_clase(CLASS_REPOSE, CLASS_REPOSE, args.limit)

    print("\n" + "=" * 74)
    print("DISTRIBUCIONES")
    print("=" * 74)
    tabla_distribucion(eating, "eating (referencia)")
    tabla_distribucion(repose, "repose (auditado)")

    eat_pct = np.array([f["pct_active"] for f in eating])
    rep_pct = np.array([f["pct_active"] for f in repose])

    print("\n" + "=" * 74)
    print("CUANTOS CLIPS DE REPOSE SUPERARIAN CADA VARA")
    print("=" * 74)
    print("\n  La vara sale de la clase eating: 'suena al menos como el X% mas debil")
    print("  de un eating confirmado'. Bajarla captura mas forrajeo (que es")
    print("  masticacion debil) pero se acerca al ruido.\n")
    print(f"  {'percentil':>10s} {'vara pct_active':>16s} {'repose marcados':>16s} {'% de repose':>12s}")
    varas = {}
    for q in PERCENTILES:
        vara = float(np.percentile(eat_pct, q))
        n = int(np.sum(rep_pct >= vara))
        varas[q] = vara
        print(f"  {q:10d} {vara:16.2f} {n:16d} {100.0*n/len(rep_pct):11.1f}%")

    q = args.detalle_percentil
    if q not in varas:
        varas[q] = float(np.percentile(eat_pct, q))
    vara = varas[q]
    for f in repose:
        f["marcado"] = f["pct_active"] >= vara

    n_marc = sum(1 for f in repose if f["marcado"])
    print("\n" + "=" * 74)
    print(f"DESGLOSE CON LA VARA DEL PERCENTIL {q}  (pct_active >= {vara:.2f})")
    print(f"{n_marc} de {len(repose)} clips de repose quedarian marcados como masticacion")
    print("=" * 74)

    desglose(repose, "sesion", "Por sesion (fecha)")
    desglose(repose, "hidrofono", "Por hidrofono")
    desglose(repose, "hora", "Por hora del dia", top=24)

    print("\n  La columna de HORA es diagnostico, no criterio: bajo la definicion")
    print("  actual la masticacion de madrugada es forrajeo, y el forrajeo es")
    print("  eating. Sirve para ver si el patron esta concentrado o repartido.")

    if args.out_csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
        with open(args.out_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["file", "sesion", "hidrofono", "hora",
                                                "pct_active", "ratio_db", "marcado"])
            w.writeheader()
            for f in repose:
                w.writerow(f)
        print(f"\nMetricas por clip guardadas en: {args.out_csv}")

    print("\nSiguiente paso: elegir la vara mirando esta tabla y recien entonces")
    print("decidir si correr relabel_repose_to_baby_eating.py (que SI mueve archivos).")
    print("Ojo: ese script todavia filtra por horario 9-22 y exige ratio_db, dos")
    print("criterios que ya no corresponden -- hay que ajustarlo antes de usarlo.")


if __name__ == "__main__":
    main()
