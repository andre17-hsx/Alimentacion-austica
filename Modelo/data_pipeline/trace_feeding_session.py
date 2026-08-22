"""
Traza la evolucion de una TANDA de alimentacion completa, clip a clip, para ver
si alguna senal sigue el descenso de intensidad que el lazo de control necesita.

POR QUE ESTO ES LO QUE HAY QUE MEDIR:

Todo lo que validamos hasta ahora (AUC, falsos positivos, deteccion) evalua la
tarea "pico de eating vs nada". Pero el lazo de control no resuelve esa tarea:
lanza alimento, espera masticacion plena, y actua cuando la intensidad CAE lo
suficiente. Necesita seguir un descenso, no clasificar dos extremos. El valor
exacto del umbral y cuantos clips seguidos exigir son decisiones del operador
sobre la escala resultante -- no numeros que este modulo deba asumir.

Y hay un motivo estructural por el que ninguna de las dos senales puede hacerlo
hoy: en el dataset, la clase 'eating' contiene SOLO la parte de eating al 100%
(se curo asi a proposito para entrenar). La fase de descenso -- exactamente el
rango donde opera el lazo -- no existe en los datos de entrenamiento. El modelo
aprendio una frontera entre dos modos bien separados con un hueco en el medio;
por eso su sigmoide satura y no hay "rampa" que cortar.

Este script mide, sobre una tanda real completa, si:
  - el indice (ratio_db, pct_active) baja de forma gradual y monotona, o
  - la probabilidad del modelo se queda pegada en 1.0 y cae de golpe al final.

Esa comparacion es la que decide cual de las dos senales puede alimentar el lazo.

QUE PASARLE: una carpeta con los clips de UNA tanda completa, desde el
lanzamiento hasta que se concluyo saciedad. Deben conservar el nombre original
(la hora se lee de ahi para ordenarlos cronologicamente). Ponla FUERA de las
carpetas de clase, para no contaminar el dataset de entrenamiento.

El modelo es opcional: si TensorFlow y best_model.keras estan disponibles, se
grafica tambien su prob_eating para comparar; si no, se traza solo el indice.

Uso (desde la raiz del repo):
    python data_pipeline/trace_feeding_session.py --dir "C:\\ruta\\a\\la\\tanda"
    python data_pipeline/trace_feeding_session.py --dir "..." --aireador-on
    python data_pipeline/trace_feeding_session.py --dir "..." --out-csv tanda.csv
"""
import os
import re
import sys
import csv
import glob
import argparse
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config/audio_io

import numpy as np

from audio_io import try_load_wav
from feeding_intensity import intensity_from_array, hay_eating

TS_RE = re.compile(r"(\d{2})_(\d{2})_(\d{4})\s+(\d{2})_(\d{2})_(\d{2})")


def timestamp_from_path(path):
    """Fecha y hora de grabacion leidas del nombre. None si no matchea."""
    m = TS_RE.search(os.path.basename(path))
    if not m:
        return None
    d, mo, y, hh, mm, ss = (int(g) for g in m.groups())
    try:
        return datetime(y, mo, d, hh, mm, ss)
    except ValueError:
        return None


def barra(valor, vmin, vmax, ancho=44):
    """Barra horizontal ASCII proporcional al valor dentro del rango."""
    if vmax <= vmin:
        return ""
    frac = (valor - vmin) / (vmax - vmin)
    frac = max(0.0, min(1.0, frac))
    n = int(round(frac * ancho))
    return "#" * n + "." * (ancho - n)


def cargar_modelo():
    """Devuelve una funcion clip->prob_eating, o None si no hay TF/modelo."""
    try:
        import tensorflow as tf
        from config import MODEL_OUT_DIR, TF_MAX_CPU_THREADS
        if TF_MAX_CPU_THREADS:
            try:
                tf.config.threading.set_intra_op_parallelism_threads(TF_MAX_CPU_THREADS)
                tf.config.threading.set_inter_op_parallelism_threads(TF_MAX_CPU_THREADS)
            except RuntimeError:
                pass
        model_path = os.path.join(MODEL_OUT_DIR, "best_model.keras")
        if not os.path.exists(model_path):
            print(f"[aviso] no existe {model_path}; se traza solo el indice.")
            return None
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model"))
        from tf_features import extract_features
        print(f"Cargando modelo desde {model_path}...")
        modelo = tf.keras.models.load_model(model_path)

        def predecir(path):
            spec, aux = extract_features(path)
            lote = {"log_mel_spectrogram": tf.expand_dims(spec, 0),
                    "aux_features": tf.expand_dims(aux, 0)}
            out = modelo(lote, training=False)
            return float(out["eating"].numpy().reshape(-1)[0]), float(out["aireador"].numpy().reshape(-1)[0])

        return predecir
    except ImportError as e:
        print(f"[aviso] TensorFlow no disponible ({e}); se traza solo el indice.")
        return None


def tendencia(valores):
    """Pendiente de una recta ajustada, en unidades por clip. Negativa = desciende."""
    if len(valores) < 3:
        return float("nan")
    x = np.arange(len(valores), dtype=float)
    return float(np.polyfit(x, np.asarray(valores, dtype=float), 1)[0])


def traza(nombre, serie, etiquetas, unidad=""):
    vals = [v for v in serie if v is not None and np.isfinite(v)]
    if not vals:
        print(f"\n--- {nombre}: sin datos ---")
        return
    vmin, vmax = min(vals), max(vals)
    print(f"\n--- {nombre} ---   rango {vmin:.2f} a {vmax:.2f}{unidad}   "
          f"(recorrido {vmax - vmin:.2f}{unidad})")
    for et, v in zip(etiquetas, serie):
        if v is None or not np.isfinite(v):
            print(f"  {et}      (sin dato)")
        else:
            print(f"  {et} {v:8.2f} |{barra(v, vmin, vmax)}|")
    p = tendencia([v for v in serie if v is not None and np.isfinite(v)])
    print(f"  pendiente: {p:+.3f}{unidad} por clip  "
          f"({'desciende' if p < 0 else 'sube' if p > 0 else 'plana'})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="carpeta con los clips de UNA tanda completa")
    ap.add_argument("--aireador-on", action="store_true",
                     help="marca que la tanda se grabo con aireacion encendida (elige el par de "
                          "umbrales correspondiente al evaluar hay_eating)")
    ap.add_argument("--out-csv", default=None, help="guarda la traza en CSV")
    ap.add_argument("--no-model", action="store_true", help="no cargar el modelo aunque este disponible")
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.dir, "**", "*.wav"), recursive=True))
    if not paths:
        raise SystemExit(f"No se encontraron .wav en {args.dir}")

    con_ts = [(timestamp_from_path(p), p) for p in paths]
    sin_ts = [p for ts, p in con_ts if ts is None]
    if sin_ts:
        print(f"[aviso] {len(sin_ts)} archivo(s) sin hora en el nombre; se ordenan al final.")
    con_ts.sort(key=lambda r: (r[0] is None, r[0]))

    predecir = None if args.no_model else cargar_modelo()

    print(f"\nTanda: {len(con_ts)} clips de {args.dir}")
    print(f"Regimen declarado: aireador {'ON' if args.aireador_on else 'OFF'}\n")

    filas = []
    for i, (ts, p) in enumerate(con_ts, start=1):
        x, sr = try_load_wav(p)
        if x is None:
            continue
        m = intensity_from_array(x, sr)
        fila = {
            "orden": i,
            "hora": ts.strftime("%H:%M:%S") if ts else "??:??:??",
            "archivo": os.path.basename(p),
            "ratio_db": m["ratio_db"],
            "pct_active": m["pct_active"],
            "indice_dice_eating": int(hay_eating(m, args.aireador_on)),
        }
        if predecir is not None:
            try:
                pe, pa = predecir(p)
                fila["prob_eating_modelo"] = pe
                fila["prob_aireador_modelo"] = pa
            except Exception as e:
                print(f"[aviso] el modelo fallo en {os.path.basename(p)}: {e}")
        filas.append(fila)
        print(f"  [{i}/{len(con_ts)}]", end="\r")

    if not filas:
        raise SystemExit("No se pudo leer ningun clip de la tanda.")
    print(" " * 30, end="\r")

    etiquetas = [f"{f['orden']:3d} {f['hora']}" for f in filas]
    traza("INDICE ratio_db", [f["ratio_db"] for f in filas], etiquetas, " dB")
    traza("INDICE pct_active", [f["pct_active"] for f in filas], etiquetas, " %")
    if "prob_eating_modelo" in filas[0]:
        traza("MODELO prob_eating", [f.get("prob_eating_modelo") for f in filas], etiquetas)

    print("\n" + "=" * 70)
    print("COMO LEER ESTO")
    print("=" * 70)
    print("El lazo de control necesita detectar que la intensidad CAE respecto al pico.")
    print("Para eso la senal tiene que descender de forma GRADUAL a lo largo de la tanda.")
    print()
    print("  - Si una senal muestra una rampa descendente con recorrido amplio, sirve.")
    print("  - Si se queda pegada arriba y cae de golpe al final, NO sirve para el lazo:")
    print("    no hay nada entre 100% y 0% que se pueda umbralizar.")
    print()
    print("Compara el recorrido y la pendiente de cada senal arriba. Ojo tambien con el")
    print("ruido clip a clip: una senal que baja pero con mucho zigzag disparara el")
    print("criterio de '3 clips seguidos por debajo' por azar.")

    if args.out_csv:
        campos = list(filas[0].keys())
        with open(args.out_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=campos)
            w.writeheader()
            w.writerows(filas)
        print(f"\nTraza guardada en {args.out_csv}")


if __name__ == "__main__":
    main()
