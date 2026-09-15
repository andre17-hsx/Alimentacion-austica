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
  aireador_db   -- energia absoluta en AIREADOR_BAND_HZ (700-4000 Hz). Para la
                   cabeza de aireador, que solo veia la CNN y aprendio "fondo
                   tranquilo = ON" al entrar sesiones con aireador debil (ver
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

# Orden FIJO. Lo usan model.py, build_aux_cache.py (columnas del CSV) y
# Monitor/predict.py. Las tres primeras son las que ve la cabeza de aireador
# (model.py las toma como prefijo con un corte [:, :N_AUX_AIREADOR], que se
# serializa sin problemas en el .keras; un gather con indices sueltos via
# Lambda no siempre recarga). La cabeza de eating ve las cuatro.
AUX_NAMES = ("aireador_db", "kurtosis", "click_rate_hz", "ratio_db")
N_AUX_FEATURES = len(AUX_NAMES)
N_AUX_AIREADOR = 3


def cache_firma():
    """Cadena que identifica TODO lo que cambia el valor de las auxiliares.
    Se guarda en cada fila de splits/aux_cache.csv; una fila cuya firma no
    coincide se recalcula. Si cambias algo de config que afecte a estas
    features y no esta aqui, la cache devolvera valores viejos sin avisar --
    agrega el parametro a esta lista."""
    return "|".join([
        f"aux={','.join(AUX_NAMES)}",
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
    """Ruta de wav -> array (N_AUX_FEATURES,) float32 en el orden de AUX_NAMES.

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
        vals = [0.0] * N_AUX_FEATURES
    out = np.array(vals, dtype=np.float32)
    out[~np.isfinite(out)] = 0.0
    return out
