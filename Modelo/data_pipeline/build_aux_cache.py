"""
Precalcula las features auxiliares del modelo (tf_features.AUX_NAMES) para
todos los clips de los splits y las guarda en splits/aux_cache.csv, para que
dataset.py las lea en vez de recalcularlas en cada epoca.

Por que: sin cache, cada muestra abria el WAV dos veces por epoca (una para
el espectrograma, otra para las auxiliares via feeding_intensity), y con
~13k clips de train eso era una parte importante de los ~20 min por epoca.
Ademas, con la tabla hecha, las features que dependen de OTROS clips
(vecinos temporales, linea base de la sesion) salen gratis: son una busqueda,
no una lectura de audio.

Incremental: si el CSV ya existe, solo se calculan los clips que no estan
(o cuya firma de preprocesamiento cambio). Asi agregar sesiones cuesta
solo esas sesiones.

Firma: la kurtosis se calcula sobre la onda YA filtrada por preprocess, asi
que si cambias el pasa-banda en config, la cache queda invalida. Se guarda
preprocess.describe() en cada fila y se recalcula lo que no coincida.

Sin TensorFlow. Paralelo con --workers (default TF_MAX_CPU_THREADS, para
respetar el mismo limite de CPU que el entrenamiento en un servidor
compartido).

Uso (desde la raiz del repo):
    python data_pipeline/build_aux_cache.py              # splits/{train,val,test}.csv
    python data_pipeline/build_aux_cache.py --workers 4
    python data_pipeline/build_aux_cache.py --force      # recalcular todo
"""
import os
import sys
import csv
import argparse
import time
from multiprocessing import Pool

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, "model"))
sys.path.insert(0, os.path.join(_REPO_ROOT, "data_pipeline"))

from config import SPLITS_DIR, TF_MAX_CPU_THREADS

AUX_CACHE_PATH = os.path.join(SPLITS_DIR, "aux_cache.csv")


def _calcular(path):
    from aux_features import aux_features_np  # numpy puro, sin TensorFlow
    return path, aux_features_np(path).tolist()


def leer_cache(path, nombres):
    """dict file -> fila. Descarta filas incompletas o con valores no
    numericos (un CSV cortado a mitad de escritura no debe colar basura)."""
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            try:
                if not r.get("file") or not r.get("firma"):
                    continue
                for n in nombres:
                    float(r[n])
            except (KeyError, TypeError, ValueError):
                continue
            out[r["file"]] = r
    return out


def aux_matrix_for(files, cache_path=None, log=print):
    """Matriz (n, N_AUX_FEATURES) float32 con las auxiliares de cada archivo,
    en el mismo orden que `files`. Lo usa dataset.py.

    Lee la cache; las filas con otra firma se ignoran. Los archivos que no
    esten se calculan aqui, en Python, antes de armar el pipeline -- asi el
    map de tf.data solo hace el espectrograma. Si faltan muchos, se avisa:
    conviene correr este script, que lo hace en paralelo y lo guarda."""
    import numpy as np
    from aux_features import AUX_NAMES, N_AUX_BASE, aux_features_np, cache_firma
    cache_path = cache_path or AUX_CACHE_PATH
    firma = cache_firma()
    cache = {f: [float(r[n]) for n in AUX_NAMES]
             for f, r in leer_cache(cache_path, AUX_NAMES).items()
             if r["firma"] == firma}
    faltan = [f for f in files if f not in cache]
    if faltan:
        log(f"  [aviso] {len(faltan)} de {len(files)} clips no estan en {os.path.basename(cache_path)} "
            f"(o cambio la config); se calculan ahora. Corre build_aux_cache.py para no repetirlo.")
        paso = max(1, len(faltan) // 10)
        for i, f in enumerate(faltan, start=1):
            cache[f] = aux_features_np(f).tolist()
            if i % paso == 0 or i == len(faltan):
                log(f"    [{i}/{len(faltan)}]")
    m = np.array([cache[f] for f in files], dtype=np.float32).reshape(len(files), N_AUX_BASE)
    return m


def contexto_para_rows(rows, base):
    """(n, N_AUX_BASE) -> (n, N_AUX_FEATURES): a cada clip le concatena las
    auxiliares de sus N_VECINOS clips anteriores dentro de su secuencia
    (mismo hidrofono, misma sesion, sin hueco > MAX_GAP_S, segun
    temporal_metrics.build_sequences) y el contador n_vecinos. Mismo criterio
    que usa Monitor/predict.py en inferencia (HistorialVecinos)."""
    import numpy as np
    from aux_features import armar_contexto, N_AUX_FEATURES, N_VECINOS
    from temporal_metrics import build_sequences
    base = np.asarray(base, dtype=np.float32)
    previos_de = {}
    secuencias, _ = build_sequences(rows)
    for seq in secuencias:
        for k, i in enumerate(seq):
            previos_de[i] = [base[j] for j in reversed(seq[max(0, k - N_VECINOS):k])]
    out = np.stack([armar_contexto(base[i], previos_de.get(i, [])) for i in range(len(rows))])
    assert out.shape == (len(rows), N_AUX_FEATURES)
    return out


def escribir_cache(path, filas, nombres):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "firma"] + list(nombres))
        w.writeheader()
        for f in sorted(filas):
            w.writerow(filas[f])
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=TF_MAX_CPU_THREADS or 2)
    ap.add_argument("--force", action="store_true", help="recalcular todo aunque ya este en la cache")
    ap.add_argument("--splits", default="train,val,test")
    args = ap.parse_args()

    from aux_features import AUX_NAMES, cache_firma
    firma = cache_firma()

    archivos = []
    for s in args.splits.split(","):
        p = os.path.join(SPLITS_DIR, f"{s.strip()}.csv")
        if not os.path.exists(p):
            print(f"[aviso] no existe {p}, se omite")
            continue
        with open(p, newline="", encoding="utf-8") as fh:
            archivos += [r["file"] for r in csv.DictReader(fh)]
    archivos = sorted(set(archivos))
    print(f"{len(archivos)} clips en los splits. Firma de preprocess: {firma}")

    # Los ilegibles/vacios no se cachean: si mas tarde se restauran, deben
    # calcularse de verdad y no quedar congelados en ceros.
    ilegibles = [f for f in archivos if not os.path.isfile(f) or os.path.getsize(f) == 0]
    if ilegibles:
        print(f"[aviso] {len(ilegibles)} archivo(s) inexistentes o vacios; se omiten (dataset.py tambien los salta)")
        archivos = [f for f in archivos if f not in set(ilegibles)]

    cache = {} if args.force else leer_cache(AUX_CACHE_PATH, AUX_NAMES)
    pendientes = [f for f in archivos if f not in cache or cache[f].get("firma") != firma]
    print(f"{len(cache)} en cache, {len(pendientes)} por calcular, {args.workers} workers")
    if not pendientes:
        print(f"Cache al dia: {AUX_CACHE_PATH}")
        return

    t0 = time.perf_counter()
    hechos = 0
    paso = max(1, len(pendientes) // 50)
    with Pool(args.workers) as pool:
        for path, vals in pool.imap_unordered(_calcular, pendientes, chunksize=8):
            fila = {"file": path, "firma": firma}
            fila.update({n: f"{v:.6f}" for n, v in zip(AUX_NAMES, vals)})
            cache[path] = fila
            hechos += 1
            if hechos % paso == 0 or hechos == len(pendientes):
                dt = time.perf_counter() - t0
                eta = dt / hechos * (len(pendientes) - hechos)
                print(f"  [{hechos}/{len(pendientes)}] {100*hechos/len(pendientes):.0f}%  "
                      f"{dt/60:.1f} min, faltan ~{eta/60:.1f} min")
                # guardado parcial: si se corta, lo hecho no se pierde
                escribir_cache(AUX_CACHE_PATH, cache, AUX_NAMES)

    escribir_cache(AUX_CACHE_PATH, cache, AUX_NAMES)
    print(f"\nListo. {len(cache)} clips en {AUX_CACHE_PATH} ({(time.perf_counter()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
