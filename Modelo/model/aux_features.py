"""
Features auxiliares del modelo, en numpy puro (sin TensorFlow). UNICA
implementacion: la usan build_aux_cache.py (precalculo para entrenar) y
tf_features.extract_features() (inferencia y clips fuera de la cache), asi que
no pueden divergir. Esta separado de tf_features.py para que la cache se pueda
calcular en procesos paralelos sin importar TensorFlow en cada uno.

Por que darselas al modelo: el CNN solo ve el log-mel, y aunque en principio
la informacion esta ahi, cada una es un CONTRASTE ESPECIFICO que la red
tendria que aprender a construir sola a partir de 128 bandas mel. Con dataset
limitado eso es pedir mucho.

  kurtosis      -- que tan afilados son los picos respecto al resto del clip.
                   Validada en un caso real (falso positivo de eating con
                   prob=0.97) donde la kurtosis (46.9) fue ~10x menor que en
                   clips reales de eating (397-708). Se calcula sobre la onda
                   YA filtrada por preprocess, igual que lo que oye el CNN.
  ratio_db      -- energia 5-12kHz vs 1-3kHz (feeding_intensity).
  click_rate_hz -- clicks discretos por segundo dentro de la banda de clicks.
                   Validado con holdout real que generaliza mucho mejor que
                   pct_active (FP en test 0.4%/0.0% contra 9.6%/0.2%) y es
                   inmune a que algo contamine la banda de referencia (caso
                   real: un tono de equipo hundio ratio_db con clicks
                   intactos).
  aireador_db   -- fraccion (dB) de la potencia del clip en AIREADOR_BAND_HZ
                   (700-4000 Hz). Para la cabeza de aireador, que solo veia la
                   CNN y aprendio "fondo tranquilo = ON" al entrar sesiones con
                   aireador debil. Relativa a la potencia total, no absoluta,
                   para que no dependa de la ganancia del hidrofono (ver
                   feeding_intensity.intensity_from_array).

ratio_db/click_rate/aireador_db se calculan sobre el audio CRUDO (sin
preprocess): ratio_db compara contra 1-3kHz y el pasa-banda lo destruiria.
"""
import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)                                # config, audio_io
sys.path.insert(0, os.path.join(_REPO_ROOT, "data_pipeline"))  # feeding_intensity, preprocess

import numpy as np

from config import (
    N_SAMPLES, CLICK_BAND_HZ, REFERENCE_BAND_HZ, AIREADOR_BAND_HZ,
    INTENSITY_WIN_S, INTENSITY_FLOOR_PERCENTILE, INTENSITY_ACTIVE_DB,
)
from audio_io import load_wav
from preprocess import bandpass_waveform, describe as describe_preprocess

# Orden FIJO de las auxiliares BASE de un clip. Lo usan build_aux_cache.py
# (columnas del CSV) y Monitor/predict.py. Las tres primeras son las que ve
# la cabeza de aireador (model.py las toma como prefijo con un corte
# [:, :N_AUX_AIREADOR], que se serializa sin problemas en el .keras; un gather
# con indices sueltos via Lambda no siempre recarga).
AUX_NAMES = ("aireador_db", "kurtosis", "click_rate_hz", "ratio_db")
N_AUX_BASE = len(AUX_NAMES)
N_AUX_AIREADOR = 3

# --- Contexto temporal: auxiliares de los clips vecinos ---
# Lo que entra al modelo NO son solo las 4 del clip: se le concatenan las
# VECINO_AUX_NAMES de cada uno de los N_VECINOS clips ANTERIORES (mismo
# hidrofono, misma sesion, sin hueco > MAX_GAP_S) y un contador n_vecinos
# (0..N_VECINOS). La idea: un clip alto tras dos altos vale mas que uno alto
# tras dos bajos, y que lo aprenda el modelo con criterio en vez de suavizarlo
# a ciegas afuera.
#
# De los vecinos van SOLO click_rate_hz y ratio_db, no las 4. La primera
# corrida con vecinos (sept-2026) copiaba las 4 y colapso en val (eating a
# todo). diagnose_aux_session_fingerprint.py mostro por que: aireador_db
# (absoluta entonces) y kurtosis varian mas ENTRE sesiones que entre
# eating/repose dentro de una sesion (kurtosis: la clase explica 0.1% de su
# varianza en regimen OFF, la sesion 44%). Una copia de una huella de sesion
# ya es un riesgo; tres copias hacen trivial memorizar sesion -> etiqueta.
# click_rate_hz (clase 60%, |d| 2.7 dentro de sesion) y ratio_db son las que
# de verdad cambian con eating, que es lo que el contexto tiene que aportar.
#
# Vecino que falta (primer clip de la sesion, hueco) se rellena con los
# valores del clip ACTUAL -- el modelo ve "sin cambio" -- y n_vecinos le dice
# cuantos habia de verdad. Se eligio esto y no ceros porque con
# BatchNormalization un cero es un valor "real" en medio de la escala.
#
# Solo la cabeza de eating ve el contexto; la de aireador sigue con las 3
# primeras del clip actual (el aireador no necesita historia).
#
# La cache (aux_cache.csv) guarda SOLO las 4 base; el contexto se arma al
# cargar (dataset.contexto_para_rows) o al vuelo (Monitor/predict.py con
# HistorialVecinos). Cambiar N_VECINOS o VECINO_AUX_NAMES no invalida la cache.
N_VECINOS = 2
VECINO_AUX_NAMES = ("click_rate_hz", "ratio_db")
_VECINO_IDX = [AUX_NAMES.index(n) for n in VECINO_AUX_NAMES]
MODEL_AUX_NAMES = tuple(AUX_NAMES) + tuple(
    f"{n}_prev{k}" for k in range(1, N_VECINOS + 1) for n in VECINO_AUX_NAMES
) + ("n_vecinos",)
N_AUX_FEATURES = len(MODEL_AUX_NAMES)  # lo que espera la entrada aux_features del modelo


def armar_contexto(actual, previos):
    """Vector (N_AUX_FEATURES,) float32 para el modelo.

    actual:  array (N_AUX_BASE,) del clip.
    previos: lista de arrays (N_AUX_BASE,) de los clips anteriores, el MAS
             RECIENTE primero; puede tener menos de N_VECINOS (o estar vacia).
             Se les toman solo las columnas VECINO_AUX_NAMES."""
    actual = np.asarray(actual, dtype=np.float32).reshape(N_AUX_BASE)
    previos = [np.asarray(p, dtype=np.float32).reshape(N_AUX_BASE)[_VECINO_IDX] for p in previos[:N_VECINOS]]
    n = len(previos)
    while len(previos) < N_VECINOS:
        previos.append(actual[_VECINO_IDX])
    return np.concatenate([actual] + previos + [np.array([n], dtype=np.float32)])


class HistorialVecinos:
    """Memoria de los ultimos clips por secuencia (hidrofono, sesion), para
    armar el contexto en inferencia clip a clip (Monitor/predict.py).

    Uso:
        previos = hist.previos(clave, ts)     # antes de predecir
        hist.registrar(clave, ts, aux_base)   # despues
    `ts` es el datetime de inicio del clip (del nombre del archivo). Un hueco
    mayor a max_gap_s corta la secuencia: los clips anteriores dejan de ser
    vecinos. Si ts es None no hay forma de saber si son contiguos: se devuelve
    sin vecinos y no se registra."""

    def __init__(self, max_gap_s):
        self.max_gap_s = max_gap_s
        self._ultimos = {}  # clave -> lista de (ts, aux), mas reciente al final

    def previos(self, clave, ts):
        if ts is None:
            return []
        lista = self._ultimos.get(clave, [])
        out = []
        t_ref = ts
        for t_prev, aux in reversed(lista):
            if (t_ref - t_prev).total_seconds() > self.max_gap_s or t_prev > t_ref:
                break
            out.append(aux)
            t_ref = t_prev
        return out[:N_VECINOS]

    def registrar(self, clave, ts, aux_base):
        if ts is None:
            return
        lista = self._ultimos.setdefault(clave, [])
        lista.append((ts, np.asarray(aux_base, dtype=np.float32).reshape(N_AUX_BASE)))
        del lista[:-N_VECINOS]


def cache_firma():
    """Cadena que identifica TODO lo que cambia el valor de las auxiliares.
    Se guarda en cada fila de splits/aux_cache.csv; una fila cuya firma no
    coincide se recalcula. Si cambias algo de config que afecte a estas
    features y no esta aqui, la cache devolvera valores viejos sin avisar --
    agrega el parametro a esta lista. `formula` es un numero de version que se
    sube a mano cuando cambia el CALCULO de una feature sin cambiar su nombre
    ni la config (v2: aireador_db paso de absoluta a relativa, sept-2026)."""
    return "|".join([
        f"aux={','.join(AUX_NAMES)}", "formula=2",
        describe_preprocess(),
        f"n_samples={N_SAMPLES}",
        f"click={CLICK_BAND_HZ}", f"ref={REFERENCE_BAND_HZ}", f"aire={AIREADOR_BAND_HZ}",
        f"win={INTENSITY_WIN_S}", f"floor={INTENSITY_FLOOR_PERCENTILE}", f"active={INTENSITY_ACTIVE_DB}",
    ])


def clip_kurtosis_np(audio):
    """Kurtosis (Fisher, igual convencion que scipy.stats.kurtosis) del clip
    completo, comprimida con log1p para que la escala sea manejable como input
    de la red -- la diferencia relativa (~10x) se sigue viendo clara despues
    del log, igual que hacemos con el propio espectrograma.

    El epsilon va sobre var (no sobre var^2): la varianza real de un clip
    normal es del orden de 1e-7, asi que var^2 ~1e-13 -- un epsilon aditivo
    ahi dominaria el denominador y arruinaria el calculo para senales
    silenciosas. Solo actua en silencio digital total."""
    audio = np.asarray(audio, dtype=np.float64)
    diff = audio - audio.mean()
    var = np.mean(diff ** 2)
    var_safe = max(var, 1e-12)
    kurt = np.mean(diff ** 4) / (var_safe ** 2) - 3.0
    return float(np.log1p(max(kurt, 0.0)))


def aux_features_np(path_str):
    """Ruta de wav -> array (N_AUX_BASE,) float32 en el orden de AUX_NAMES.
    Son las auxiliares del clip SOLO; el contexto de vecinos se arma aparte
    con armar_contexto().

    Si el clip es ilegible o algun valor no es finito, se devuelve 0 en esa
    posicion en vez de NaN: un NaN aqui envenena el gradiente del batch."""
    from feeding_intensity import feeding_intensity
    try:
        data, sr = load_wav(path_str)
        filtrado = bandpass_waveform(data, sr).astype(np.float32)
        filtrado = np.pad(filtrado, (0, max(N_SAMPLES - len(filtrado), 0)))[:N_SAMPLES]
        kurt = clip_kurtosis_np(filtrado)
        m = feeding_intensity(path_str)
        vals = [m["aireador_db"], kurt, m["click_rate_hz"], m["ratio_db"]]  # orden de AUX_NAMES
    except Exception:
        vals = [0.0] * N_AUX_BASE
    out = np.array(vals, dtype=np.float32)
    out[~np.isfinite(out)] = 0.0
    return out
