"""
Encuentra clips cuya etiqueta contradice el criterio de clics del 25/09/2026:

    clics SUELTOS     -> repose / repose_aireation (segun el aireador)
    clics SOSTENIDOS  -> eating / eating_aireation

y los lista por rachas para escucharlos en Audacity y moverlos a mano.

Por que no click_rate_hz: mide CUANTOS clics hay, no COMO se reparten. Diez
clics en un golpe de 2 s y diez repartidos en 30 s dan la misma tasa, pero el
primero es "suelto" y el segundo "sostenido". Sobre las sesiones ya escuchadas
el click_rate separo poco (solo el 14% del eating bajo pasaba el p95 del
reposo con aireador).

Medida: COBERTURA. El clip se parte en tramos de --seg segundos (default 2);
un tramo "tiene clics" si tiene al menos --min-clics inicios de click (default
2, misma deteccion que click_rate_hz, feeding_intensity.click_onsets_s).
cobertura = % de tramos con clics. Sostenido = clics en la mayor parte del
clip, asi que el corte natural es 50%.

  - repose*  con cobertura >= --sostenido (default 50)  -> "sostenido en reposo?"
  - eating*  con cobertura <  --suelto    (default 25)  -> "sueltos en eating?"
  Entre 25 y 50 es zona gris: no se marca.

Lee audio (no esta en aux_cache): la primera vez tarda (paralelo con
--workers). Guarda splits/cobertura_cache.csv y solo recalcula lo nuevo o si
cambian --seg/--min-clics.

Uso (desde la raiz del repo):
    python data_pipeline/find_click_density_mismatch.py                       # train,val,test
    python data_pipeline/find_click_density_mismatch.py --splits test --sesiones 12_06_2026
    python data_pipeline/find_click_density_mismatch.py --out-csv candidatos.csv
"""
import os
import sys
import csv
import argparse
from collections import defaultdict
from multiprocessing import Pool

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, "model"))
sys.path.insert(0, os.path.join(_REPO_ROOT, "data_pipeline"))

import numpy as np

from config import SPLITS_DIR, TF_MAX_CPU_THREADS
from temporal_metrics import build_sequences, timestamp_from_path

CACHE_PATH = os.path.join(SPLITS_DIR, "cobertura_cache.csv")
REPOSO = ("repose", "repose_aireation")
EATING = ("eating", "eating_aireation")


def cobertura_de(args):
    """(path, seg_s, min_clics) -> (path, cobertura %, clics totales) o None si no se lee."""
    path, seg_s, min_clics = args
    from audio_io import try_load_wav
    from feeding_intensity import click_onsets_s
    x, sr = try_load_wav(path)
    if x is None:
        return path, None, None
    t, dur = click_onsets_s(x, sr)
    n_seg = max(1, int(dur // seg_s))
    conteo = np.bincount(np.minimum((t // seg_s).astype(int), n_seg - 1), minlength=n_seg)
    return path, 100.0 * float((conteo >= min_clics).mean()), int(len(t))


def firma(seg_s, min_clics):
    return f"seg={seg_s}|min={min_clics}"


def leer_cache(f):
    if not os.path.exists(CACHE_PATH):
        return {}
    with open(CACHE_PATH, newline="", encoding="utf-8") as fh:
        return {r["file"]: (float(r["cobertura"]), int(r["clics"]))
                for r in csv.DictReader(fh) if r.get("firma") == f}


def escribir_cache(datos, f):
    tmp = CACHE_PATH + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "firma", "cobertura", "clics"])
        for p in sorted(datos):
            w.writerow([p, f, f"{datos[p][0]:.2f}", datos[p][1]])
    os.replace(tmp, CACHE_PATH)


def hora(path):
    ts = timestamp_from_path(path)
    return ts.strftime("%H:%M:%S") if ts else "??"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--sesiones", default="", help="solo estas sesiones, separadas por coma")
    ap.add_argument("--seg", type=float, default=2.0, help="largo del tramo en s (default 2)")
    ap.add_argument("--min-clics", type=int, default=2, help="clics para que un tramo cuente (default 2)")
    ap.add_argument("--sostenido", type=float, default=50, help="cobertura %% desde la que es sostenido (default 50)")
    ap.add_argument("--suelto", type=float, default=25, help="cobertura %% por debajo de la cual es suelto (default 25)")
    ap.add_argument("--min-racha", type=int, default=2, help="clips seguidos para listar una racha (default 2)")
    ap.add_argument("--workers", type=int, default=TF_MAX_CPU_THREADS or 2)
    ap.add_argument("--out-csv", default="", help="opcional: escribe todos los clips marcados en este CSV")
    args = ap.parse_args()
    solo = {s.strip() for s in args.sesiones.split(",") if s.strip()}

    rows = []
    for s in (x.strip() for x in args.splits.split(",") if x.strip()):
        with open(os.path.join(SPLITS_DIR, f"{s}.csv"), newline="", encoding="utf-8") as fh:
            rows += [dict(r, split=s) for r in csv.DictReader(fh)
                     if r.get("source", "real") == "real" and (not solo or r["session"] in solo)]
    if not rows:
        raise SystemExit("No hay clips con esos filtros.")
    # Un archivo que no esta donde dice el CSV casi siempre es un clip movido a
    # mano sin correr sync_splits_after_relabel.py todavia: un solo aviso, no
    # uno por clip. Los de 0 bytes si se listan: son archivos rotos de verdad.
    faltan_disco = [r for r in rows if not os.path.isfile(r["file"])]
    vacios = [r["file"] for r in rows if os.path.isfile(r["file"]) and os.path.getsize(r["file"]) == 0]
    if faltan_disco:
        por = defaultdict(int)
        for r in faltan_disco:
            por[(r["split"], r["session"])] += 1
        print(f"[aviso] {len(faltan_disco)} clips de los CSV no estan en disco (movidos sin sync?); se omiten:")
        for (s, ses), n in sorted(por.items()):
            print(f"    {s} {ses}: {n}")
        print("  Corre sync_splits_after_relabel.py --apply y vuelve a correr este script.")
    for p in vacios:
        print(f"[aviso] archivo vacio (0 bytes): {p}")
    rows = [r for r in rows if os.path.isfile(r["file"]) and os.path.getsize(r["file"]) > 0]

    # --- cobertura por clip (con cache) ---
    f = firma(args.seg, args.min_clics)
    todo = leer_cache(f)  # filas de otra firma (otro --seg/--min-clics) se descartan
    faltan = sorted({r["file"] for r in rows} - set(todo))
    if faltan:
        print(f"Calculando cobertura de {len(faltan)} clips ({args.workers} workers)...")
        paso = max(1, len(faltan) // 20)
        with Pool(args.workers) as pool:
            for k, (p, cob, n) in enumerate(pool.imap_unordered(
                    cobertura_de, [(p, args.seg, args.min_clics) for p in faltan], chunksize=8), start=1):
                if cob is not None:
                    todo[p] = (cob, n)
                if k % paso == 0 or k == len(faltan):
                    print(f"  [{k}/{len(faltan)}]")
                    escribir_cache(todo, f)
    rows = [r for r in rows if r["file"] in todo]
    cob = np.array([todo[r["file"]][0] for r in rows])

    # --- 1. distribucion por clase: si no separa, el criterio automatico no sirve ---
    print(f"\nCobertura (% de tramos de {args.seg:g}s con >= {args.min_clics} clics) por clase:")
    print(f"  {'split':>5s}  {'clase':>16s}  {'n':>5s}  {'p10':>5s}  {'p50':>5s}  {'p90':>5s}")
    for s in sorted({r["split"] for r in rows}):
        for lab in REPOSO + EATING:
            v = cob[[i for i, r in enumerate(rows) if r["split"] == s and r["label"] == lab]]
            if len(v):
                p10, p50, p90 = np.percentile(v, [10, 50, 90])
                print(f"  {s:>5s}  {lab:>16s}  {len(v):5d}  {p10:5.0f}  {p50:5.0f}  {p90:5.0f}")

    # --- 2. marcar y agrupar en rachas ---
    def marca(i):
        lab = rows[i]["label"]
        if lab in REPOSO and cob[i] >= args.sostenido:
            return "sostenido en reposo"
        if lab in EATING and cob[i] < args.suelto:
            return "sueltos en eating"
        return None

    marcas = [marca(i) for i in range(len(rows))]
    rachas = []  # (tipo, [indices])
    for seq in build_sequences(rows)[0]:
        actual, tipo = [], None
        for i in seq + [None]:
            m = marcas[i] if i is not None else None
            if m is not None and m == tipo and rows[i]["label"] == rows[actual[-1]]["label"]:
                actual.append(i)
                continue
            if tipo is not None and len(actual) >= args.min_racha:
                rachas.append((tipo, actual))
            actual, tipo = ([i], m) if m is not None else ([], None)

    por_ses = defaultdict(lambda: defaultdict(int))
    for tipo, idx in rachas:
        r0 = rows[idx[0]]
        por_ses[(r0["split"], r0["session"], r0["label"])][tipo] += len(idx)

    print(f"\nClips marcados en rachas de >= {args.min_racha}, por sesion:")
    print(f"  {'split':>5s}  {'sesion':>10s}  {'clase':>16s}  {'sostenido en reposo':>19s}  {'sueltos en eating':>17s}")
    for k in sorted(por_ses, key=lambda k: -sum(por_ses[k].values())):
        print(f"  {k[0]:>5s}  {k[1]:>10s}  {k[2]:>16s}  {por_ses[k]['sostenido en reposo']:19d}  "
              f"{por_ses[k]['sueltos en eating']:17d}")

    # --- 3. rachas para escuchar ---
    print("\nRachas (de mas larga a mas corta):")
    for tipo, idx in sorted(rachas, key=lambda x: -len(x[1])):
        r0 = rows[idx[0]]
        print(f"\n  [{tipo}] {r0['split']} {r0['session']} hid {r0.get('hydrophone', '')} {r0['label']}  "
              f"{hora(r0['file'])} -> {hora(rows[idx[-1]]['file'])}  {len(idx)} clips  "
              f"cobertura media {np.mean(cob[idx]):.0f}%")
        print(f"    {r0['file']}")

    if args.out_csv:
        with open(args.out_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["tipo", "split", "session", "hydrophone", "label", "cobertura", "clics", "file"])
            for tipo, idx in rachas:
                for i in idx:
                    r = rows[i]
                    w.writerow([tipo, r["split"], r["session"], r.get("hydrophone", ""), r["label"],
                                f"{cob[i]:.0f}", todo[r["file"]][1], r["file"]])
        print(f"\nLista completa en {args.out_csv}")

    print("\nEs un orden de escucha, no un veredicto. Lo que se confirme: mover el archivo a la")
    print("carpeta de su clase y correr sync_splits_after_relabel.py.")


if __name__ == "__main__":
    main()
