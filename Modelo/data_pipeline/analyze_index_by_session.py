"""
Agrupa por sesion/hidrofono los clips de una clase cuyo indice de intensidad se
parece al de la clase contraria, para distinguir mal etiquetado puntual de un
problema real de la metrica.

Por que existe: la calibracion de ratio_db mostro que en regimen aireador OFF la
clase 'repose' tiene una cola muy ancha hacia arriba --
    p10=-10.40  p25=-8.69  p50=-6.32  p75=+0.47  p90=+5.35   (sd=6.18)
cuando la mediana de 'eating' es +5.61. O sea que ~10-25% de los clips
etiquetados como reposo puntuan como si hubiera masticacion. Esa cola es lo que
hunde el AUC del regimen OFF a 0.869, frente a 0.985 del regimen ON (donde
'repose_aireation' es mucho mas compacto, sd=1.59).

Ya nos paso dos veces en este proyecto que una cola asi era etiquetado malo
concentrado en pocas sesiones (los clips con ruido de hidrofono, y la sesion
13_06_2026), no un defecto de la metrica. Este script aplica el mismo
diagnostico que funciono entonces, pero sobre el indice y sin necesitar el
modelo entrenado: si los clips anomalos se concentran en pocas sesiones, es
etiquetado; si estan repartidos parejo, es la metrica.

Uso (desde la raiz del repo):
    python data_pipeline/analyze_index_by_session.py
    python data_pipeline/analyze_index_by_session.py --class ultramix_repose_aireation --threshold -2.55
"""
import os
import re
import sys
import argparse
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config/audio_io

import numpy as np

from config import ROOT_DIR, CLASS_REPOSE
from audio_io import list_class_wavs, try_load_wav, hydrophone_id_from_path
from feeding_intensity import intensity_from_array

DATE_RE = re.compile(r"(\d{2}_\d{2}_\d{4})")


def session_key_from_path(path):
    """Misma convencion que split_dataset.py: la sesion es la fecha del nombre."""
    m = DATE_RE.search(os.path.basename(path))
    return m.group(1) if m else "unknown_date"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--class", dest="class_name", default=CLASS_REPOSE,
                     help="carpeta de la clase a auditar (default: la de reposo sin aireacion)")
    ap.add_argument("--metric", default="ratio_db", choices=["ratio_db", "pct_active"])
    ap.add_argument("--threshold", type=float, default=3.16,
                     help="valor por encima del cual un clip SIN eating se considera anomalo. "
                          "Default 3.16 = umbral optimo de ratio_db en regimen OFF")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--min-clips", type=int, default=10,
                     help="ignora sesiones con menos clips que esto al sacar conclusiones")
    ap.add_argument("--list-session", default=None,
                     help="en vez del resumen por sesion, lista los clips concretos de esta "
                          "sesion ordenados de mas a menos anomalo, para escucharlos (ej. 05_06_2026)")
    ap.add_argument("--top", type=int, default=20, help="cuantos clips listar con --list-session")
    args = ap.parse_args()

    paths = list_class_wavs(ROOT_DIR, args.class_name)
    if args.limit:
        paths = paths[:args.limit]
    total = len(paths)
    if total == 0:
        raise SystemExit(f"No se encontraron wavs en {ROOT_DIR}/{args.class_name}")

    print(f"Auditando {args.class_name}: {total} clips")
    print(f"Anomalo = {args.metric} >= {args.threshold}\n")

    if args.list_session:
        paths = [p for p in paths if session_key_from_path(p) == args.list_session]
        if not paths:
            raise SystemExit(f"No hay clips de la sesion {args.list_session} en {args.class_name}")
        total = len(paths)
        print(f"Listando los clips de la sesion {args.list_session} ({total} clips)\n")

    step = max(1, total // 20)
    vals = defaultdict(list)
    por_clip = []
    for i, p in enumerate(paths, start=1):
        x, sr = try_load_wav(p)
        if x is not None:
            m = intensity_from_array(x, sr)
            vals[(session_key_from_path(p), hydrophone_id_from_path(p))].append(m[args.metric])
            por_clip.append((m[args.metric], m["ratio_db"], m["pct_active"], p))
        if i % step == 0 or i == total:
            print(f"  [{i}/{total}] {100*i/total:.0f}%")

    if args.list_session:
        por_clip.sort(key=lambda r: -r[0])
        print(f"\nLos {min(args.top, len(por_clip))} mas anomalos (mas parecidos a eating) primero:")
        print(f"  {'ratio_db':>9s} {'pct_active':>11s}  archivo")
        for _v, rd, pa, p in por_clip[:args.top]:
            print(f"  {rd:9.2f} {pa:10.2f}%  {p}")
        print(f"\nEscucha estos primero. Si tienen masticacion real, la sesion esta mal")
        print("etiquetada; si suenan a reposo, el problema es de la metrica en este regimen.")
        return

    filas = []
    for (ses, hid), v in vals.items():
        v = np.array(v)
        filas.append((ses, hid, len(v), float(np.mean(v)), float(np.median(v)),
                      100.0 * float(np.mean(v >= args.threshold))))
    filas.sort(key=lambda r: -r[5])

    print(f"\n{'sesion':14s} {'hid':>5s} {'n':>6s} {'media':>8s} {'mediana':>9s} {'% anomalo':>11s}")
    for ses, hid, n, mean, med, pct in filas:
        marca = "  <-- revisar" if pct >= 40 and n >= args.min_clips else ""
        print(f"{ses:14s} {hid:>5s} {n:6d} {mean:8.2f} {med:9.2f} {pct:10.1f}%{marca}")

    grandes = [r for r in filas if r[2] >= args.min_clips]
    if len(grandes) >= 2:
        pcts = np.array([r[5] for r in grandes])
        media, sd = float(np.mean(pcts)), float(np.std(pcts))
        n_anom = sum(1 for r in grandes if r[5] >= 40)
        print(f"\nSesiones con >={args.min_clips} clips: {len(grandes)}   "
              f"% anomalo promedio: {media:.1f}%   desviacion: {sd:.1f}%")
        if sd > media * 0.6 and n_anom > 0:
            print(f"Concentrado: {n_anom} sesion(es) muy por encima del resto. Escucha las")
            print("marcadas '<-- revisar': si tienen masticacion real, estan mal etiquetadas y")
            print("conviene corregirlas (mejora el indice Y el modelo). Usa quarantine_session.py")
            print("solo si resultan dudosas de verdad, no para hacer que el numero se vea bien.")
        else:
            print("Repartido parejo entre sesiones: NO parece etiquetado malo puntual, sino que")
            print("la metrica no separa bien en este regimen. Ahi toca mejorar la metrica")
            print("(combinarla con otra) en vez de tocar los datos.")
    else:
        print("\nMuy pocas sesiones con datos suficientes para concluir.")


if __name__ == "__main__":
    main()
