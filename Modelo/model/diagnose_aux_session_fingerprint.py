"""
Responde: ¿las auxiliares (en especial aireador_db) separan eating de repose,
o separan SESIONES? Se agrego tras la corrida 2026-09-15 (aireador_db
absoluta + 2 vecinos) que colapso en val: train 97-99% y val eating a TODO.
La hipotesis es que aireador_db, al ser dB absolutos, cambia con la ganancia
del hidrofono de cada dia (eating va de -79 a -97 dB segun sesion), y con las
copias de los vecinos la cabeza de eating la usa como huella de sesion en vez
de como senal. ratio_db y click_rate_hz son relativas y no deberian sufrirlo:
sirven de referencia de "feature sana".

Solo usa splits/aux_cache.csv (sin audio, sin TensorFlow). Para cada feature
y por regimen de aireador (ON/OFF por separado, porque aireador_db SI debe
diferir entre regimenes: ese es su trabajo) reporta:

  1. Descomposicion de varianza: que fraccion de la varianza total explica
     la sesion y cual explica la clase (eating vs no). Si la sesion explica
     mucho mas que la clase, la feature es una huella.
  2. Separacion DENTRO de cada sesion: d de Cohen (eating - repose) en las
     sesiones que tienen ambas clases. Si la mediana de |d| es chica, la
     feature no distingue eating de repose cuando se controla la sesion.
  3. Tabla por sesion (split, sesion, hid, regimen, n por clase, medias, d).
  4. Para cada sesion de val: la sesion de train con media de aireador_db mas
     parecida y su fraccion de eating. Si las sesiones de val "caen" cerca de
     sesiones de train que son casi todas eating, explica el colapso.

Uso (desde la raiz del repo):
    python model/diagnose_aux_session_fingerprint.py
    python model/diagnose_aux_session_fingerprint.py --feature aireador_db --min-clips 10
    python model/diagnose_aux_session_fingerprint.py --cache otra/aux_cache.csv
"""
import os
import sys
import csv
import argparse
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import numpy as np

from config import SPLITS_DIR

AUX_NAMES = ("aireador_db", "kurtosis", "click_rate_hz", "ratio_db")
AUX_CACHE_PATH = os.path.join(SPLITS_DIR, "aux_cache.csv")


def es_eating(label):
    return label in ("eating", "eating_aireation")


def es_aireador(label):
    return label.endswith("_aireation")


def cargar(cache_path, splits):
    """Une los splits con la cache. Devuelve lista de dicts con split,
    session, hydrophone, label, y las 4 auxiliares como float."""
    cache = {}
    firmas = set()
    with open(cache_path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            try:
                cache[r["file"]] = {n: float(r[n]) for n in AUX_NAMES}
                firmas.add(r.get("firma", ""))
            except (KeyError, ValueError):
                continue
    if len(firmas) > 1:
        print(f"[aviso] la cache mezcla {len(firmas)} firmas distintas; los valores pueden no ser comparables")

    rows, faltan = [], 0
    for s in splits:
        p = os.path.join(SPLITS_DIR, f"{s}.csv")
        with open(p, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                v = cache.get(r["file"])
                if v is None:
                    faltan += 1
                    continue
                rows.append({"split": s, "session": r["session"], "hydrophone": r["hydrophone"],
                             "label": r["label"], **v})
    if faltan:
        print(f"[aviso] {faltan} clips de los splits no estan en la cache; se omiten")
    return rows


def descomponer_varianza(vals, sesiones, clases):
    """Fraccion de la varianza total (SS) explicada por sesion y por clase,
    cada una por separado (ANOVA de un factor). No suman 1: son dos
    preguntas independientes sobre la misma varianza."""
    vals = np.asarray(vals, dtype=np.float64)
    ss_total = np.sum((vals - vals.mean()) ** 2)
    if ss_total == 0:
        return 0.0, 0.0

    def fraccion(grupos):
        ss = 0.0
        for g in set(grupos):
            m = vals[grupos == g]
            ss += len(m) * (m.mean() - vals.mean()) ** 2
        return ss / ss_total

    return fraccion(np.asarray(sesiones)), fraccion(np.asarray(clases))


def cohen_d(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / s) if s > 0 else float("nan")


def analizar_feature(rows, feat, regimen_on, min_clips):
    sub = [r for r in rows if es_aireador(r["label"]) == regimen_on]
    if not sub:
        return
    nombre_reg = "aireador ON" if regimen_on else "aireador OFF"
    print(f"\n--- {feat} | {nombre_reg} | {len(sub)} clips ---")

    vals = [r[feat] for r in sub]
    ses = [f"{r['session']}/{r['hydrophone']}" for r in sub]
    cls = [es_eating(r["label"]) for r in sub]
    f_ses, f_cls = descomponer_varianza(vals, ses, cls)
    print(f"  varianza explicada por SESION: {100*f_ses:5.1f}%   por CLASE (eating/no): {100*f_cls:5.1f}%"
          f"   ({len(set(ses))} sesiones)")

    # separacion dentro de cada sesion
    por_ses = defaultdict(lambda: {"eat": [], "rep": [], "split": set()})
    for r, s, v, c in zip(sub, ses, vals, cls):
        por_ses[s]["eat" if c else "rep"].append(v)
        por_ses[s]["split"].add(r["split"])

    filas = []
    for s, d in por_ses.items():
        if len(d["eat"]) >= min_clips and len(d["rep"]) >= min_clips:
            filas.append((s, "+".join(sorted(d["split"])), len(d["eat"]), len(d["rep"]),
                          np.mean(d["eat"]), np.mean(d["rep"]), cohen_d(d["eat"], d["rep"])))
    if filas:
        ds = np.array([f[6] for f in filas])
        ds = ds[np.isfinite(ds)]
        medias_ses = np.array([np.mean(d["eat"] + d["rep"]) for d in por_ses.values()])
        print(f"  sesiones con ambas clases (>= {min_clips} c/u): {len(filas)}")
        print(f"  |d| eating-repose DENTRO de sesion: mediana {np.median(np.abs(ds)):.2f}, "
              f"IQR {np.percentile(np.abs(ds), 25):.2f}-{np.percentile(np.abs(ds), 75):.2f}; "
              f"signo consistente en {100*np.mean(ds > 0) if len(ds) else 0:.0f}% (eating > repose)")
        print(f"  medias por sesion: rango {medias_ses.min():.2f} a {medias_ses.max():.2f}, std {medias_ses.std():.2f}"
              f"   <- si esta std es mayor que la diferencia eating-repose de arriba, la sesion pesa mas que la clase")
        print(f"  {'sesion/hid':<22} {'split':<10} {'n_eat':>5} {'n_rep':>5} {'m_eat':>8} {'m_rep':>8} {'d':>6}")
        for f in sorted(filas, key=lambda f: f[4]):
            print(f"  {f[0]:<22} {f[1]:<10} {f[2]:>5} {f[3]:>5} {f[4]:>8.2f} {f[5]:>8.2f} {f[6]:>6.2f}")
    else:
        print(f"  ninguna sesion tiene >= {min_clips} clips de cada clase; no se puede medir la separacion intra-sesion")
        print("  (todas las sesiones son de una sola clase: la feature NO puede distinguir clase de sesion en estos datos)")


def val_vs_train(rows, feat):
    """Para cada sesion de val, la sesion de train mas cercana en media de
    `feat` (mismo regimen) y la fraccion de eating de esa sesion de train."""
    print(f"\n=== sesiones de val vs train mas cercana en {feat} (mismo regimen) ===")
    agg = defaultdict(list)
    for r in rows:
        agg[(r["split"], es_aireador(r["label"]), f"{r['session']}/{r['hydrophone']}")].append(r)
    train = {(reg, s): (np.mean([r[feat] for r in rs]), np.mean([es_eating(r["label"]) for r in rs]), len(rs))
             for (sp, reg, s), rs in agg.items() if sp == "train"}
    print(f"  {'val sesion/hid':<22} {'reg':<4} {'n':>5} {'%eat_val':>8} {'media':>8} | {'train mas cercana':<22} {'media':>8} {'%eat_tr':>7} {'n_tr':>5}")
    for (sp, reg, s), rs in sorted(agg.items(), key=str):
        if sp != "val":
            continue
        m = np.mean([r[feat] for r in rs])
        pe = np.mean([es_eating(r["label"]) for r in rs])
        cand = [(abs(m - mt), st, mt, pt, n) for (rt, st), (mt, pt, n) in train.items() if rt == reg]
        if not cand:
            continue
        _, st, mt, pt, n = min(cand)
        print(f"  {s:<22} {'ON' if reg else 'OFF':<4} {len(rs):>5} {100*pe:>7.0f}% {m:>8.2f} | {st:<22} {mt:>8.2f} {100*pt:>6.0f}% {n:>5}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=AUX_CACHE_PATH)
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--feature", default=None, help="solo esta feature (default: las 4)")
    ap.add_argument("--min-clips", type=int, default=10,
                    help="minimo de clips de cada clase para medir separacion dentro de una sesion")
    args = ap.parse_args()

    if not os.path.exists(args.cache):
        sys.exit(f"no existe {args.cache}; corre data_pipeline/build_aux_cache.py primero")
    rows = cargar(args.cache, [s.strip() for s in args.splits.split(",")])
    print(f"{len(rows)} clips con auxiliares")

    feats = [args.feature] if args.feature else list(AUX_NAMES)
    for feat in feats:
        print(f"\n===== {feat} =====")
        for reg in (False, True):
            analizar_feature(rows, feat, reg, args.min_clips)

    val_vs_train(rows, "aireador_db")

    print("\nComo leerlo: para aireador_db, si 'varianza por SESION' >> 'por CLASE' y la |d| intra-sesion es"
          "\nbaja (< ~0.5) mientras ratio_db/click_rate_hz dan |d| clara, aireador_db es huella de sesion y"
          "\nno senal de eating: hacerla relativa y sacarla de la cabeza eating y de los vecinos.")


if __name__ == "__main__":
    main()
