"""
Extraccion de features en TensorFlow puro (tf.signal), para usar dentro de un
tf.data pipeline (map en grafo, sin pasar por numpy). Convierte cada clip WAV
en (log-mel spectrogram de tamano fijo, features auxiliares escalares).

Las features auxiliares son estadisticas sobre la forma de onda completa que
el CNN no ve directamente via el espectrograma (el espectrograma solo captura
estructura tiempo-frecuencia, no que tan "afilados" son los picos respecto al
resto del clip). Actualmente: kurtosis del clip -- validado en un caso real
(falso positivo de eating con prob=0.97) donde la kurtosis (46.9) fue ~10x
menor que en clips reales de eating (397-708), una diferencia clara que el
espectrograma solo no estaba explotando.
"""
import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)                                # config, audio_io
sys.path.insert(0, os.path.join(_REPO_ROOT, "data_pipeline"))  # feeding_intensity

import numpy as np
import tensorflow as tf

from config import (
    TARGET_SR, N_SAMPLES, STFT_FRAME_LENGTH, STFT_FRAME_STEP,
    N_MELS, MEL_FMIN_HZ, MEL_FMAX_HZ,
)
from audio_io import load_wav as _load_wav_np
from preprocess import bandpass_waveform as _bandpass_waveform


def frames_count():
    """Numero de frames temporales que produce el STFT para un clip de N_SAMPLES.
    Se usa para declarar el input_shape del modelo (debe ser estatico)."""
    return 1 + (N_SAMPLES - STFT_FRAME_LENGTH) // STFT_FRAME_STEP


def load_audio(path):
    """Lee un WAV mono PCM16/32 y devuelve la forma de onda como float32 en [-1,1].

    Usa audio_io.load_wav (Python wave de la stdlib) en vez de
    tf.audio.decode_wav: este ultimo es mucho mas estricto y rechaza WAVs con
    chunks extra de metadata (comunes en exports de interfaces de audio como
    ULTRAMIX) que son perfectamente validos y que nuestro propio lector si
    acepta. Se envuelve con tf.py_function para poder usarlo dentro del
    pipeline de tf.data.

    Aqui es tambien donde se aplica el preprocesamiento de forma de onda
    (preprocess.bandpass_waveform, no-op si esta desactivado en config). Se hace
    en ESTE punto y no en audio_io.load_wav a proposito: load_wav lo usa tambien
    feeding_intensity() para calcular ratio_db, que compara 5-12kHz contra
    1-3kHz y quedaria destruido si le llegara la señal ya filtrada (ver la nota
    en preprocess.py). Colgado aqui, el filtro afecta al espectrograma y a la
    kurtosis -- lo que oye el CNN -- y llega solo tanto al entrenamiento como a
    Monitor/predict.py, que reusa extract_features()."""
    def _load(path_tensor):
        path_str = path_tensor.numpy().decode("utf-8")
        data, sr = _load_wav_np(path_str)
        data = _bandpass_waveform(data, sr)
        return data.astype(np.float32)

    audio = tf.py_function(_load, [path], Tout=tf.float32)
    audio.set_shape([None])
    return audio


def pad_or_crop(audio, n_samples=N_SAMPLES):
    """Fuerza el clip a exactamente n_samples: rellena con ceros si es mas corto,
    recorta si es mas largo. set_shape fija la forma estatica para que el STFT
    pueda inferir num_spectrogram_bins como entero de Python (no tensor)."""
    length = tf.shape(audio)[0]
    pad_len = tf.maximum(n_samples - length, 0)
    audio = tf.pad(audio, [[0, pad_len]])
    audio = audio[:n_samples]
    audio.set_shape([n_samples])
    return audio


def log_mel_spectrogram(audio):
    stft = tf.signal.stft(
        audio, frame_length=STFT_FRAME_LENGTH, frame_step=STFT_FRAME_STEP,
        fft_length=STFT_FRAME_LENGTH,
    )
    magnitude = tf.abs(stft)  # (frames, freq_bins)

    num_spectrogram_bins = magnitude.shape[-1]
    mel_weight = tf.signal.linear_to_mel_weight_matrix(
        num_mel_bins=N_MELS, num_spectrogram_bins=num_spectrogram_bins,
        sample_rate=TARGET_SR, lower_edge_hertz=MEL_FMIN_HZ, upper_edge_hertz=MEL_FMAX_HZ,
    )
    mel = tf.tensordot(magnitude, mel_weight, axes=1)
    mel.set_shape([frames_count(), N_MELS])

    log_mel = tf.math.log(mel + 1e-6)
    return log_mel  # (frames, N_MELS)


N_AUX_FEATURES = 3  # kurtosis, ratio_db, click_rate_hz


def indice_aux(path_str):
    """Calcula en numpy las features del indice de intensidad para un clip.

    Por que dárselas al modelo: el CNN solo ve el log-mel, y aunque en principio
    la informacion esta ahi, ratio_db es un CONTRASTE ESPECIFICO entre dos bandas
    (5-12kHz vs 1-3kHz) que la red tendria que aprender a construir sola a partir
    de 128 bandas mel. Con dataset limitado eso es pedir mucho. Pasarselo
    explicito es la misma idea que ya funciono con la kurtosis.

    click_rate_hz (no pct_active): validado con separacion train/test real
    (validate_index_holdout.py --m2 click_rate_hz) que generaliza mucho mejor
    que pct_active -- FP en TEST 0.4%/0.0% (OFF/ON) contra 9.6%/0.2%. Cuenta
    clicks discretos DENTRO de la banda de clicks (nunca mira la banda de
    referencia), asi que tambien es inmune al modo de falla real que rompio
    ratio_db en un caso confirmado (un tono de equipo contaminando la banda de
    referencia hundio ratio_db a 0% pese a clicks reales y regulares -- ver el
    comentario de INTENSITY_THRESHOLDS en config.py para el historial completo).

    Devuelve (ratio_db, click_rate_hz). Si el clip es ilegible o degenerado,
    valores neutros en vez de NaN: un NaN aqui envenena el gradiente del batch."""
    import numpy as _np
    from feeding_intensity import feeding_intensity
    try:
        m = feeding_intensity(path_str)
        r, c = m["ratio_db"], m["click_rate_hz"]
        if not _np.isfinite(r):
            r = 0.0
        return _np.float32(r), _np.float32(c)
    except Exception:
        return _np.float32(0.0), _np.float32(0.0)


def clip_kurtosis(audio):
    """Kurtosis (Fisher, igual convencion que scipy.stats.kurtosis) del clip
    completo. Comprimida con log1p para que la escala sea manejable como
    input de la red -- la diferencia relativa (~10x) se sigue viendo clara
    despues del log, igual que hacemos con el propio espectrograma."""
    mean = tf.reduce_mean(audio)
    diff = audio - mean
    var = tf.reduce_mean(tf.square(diff))
    fourth_moment = tf.reduce_mean(tf.pow(diff, 4))
    # el epsilon va sobre var (no sobre var^2): la varianza real de un clip
    # normal es del orden de 1e-7, asi que var^2 ~1e-13/1e-14 -- un epsilon
    # aditivo ahi (ej. 1e-12) domina el denominador y arruina el calculo para
    # señales silenciosas. tf.maximum sobre var solo actua en el caso
    # patologico de silencio digital total (var~0), no en audio normal.
    var_safe = tf.maximum(var, 1e-12)
    kurt = fourth_moment / tf.square(var_safe) - 3.0
    kurt = tf.maximum(kurt, 0.0)
    return tf.math.log1p(kurt)


def extract_features(path):
    """Punto de entrada usado por dataset.py: ruta de wav -> (espectrograma,
    features auxiliares). Espectrograma: tensor (frames, N_MELS, 1). Aux:
    tensor (N_AUX_FEATURES,) = [kurtosis, ratio_db, click_rate_hz].

    Las tres son escalares con escalas muy distintas (log1p-kurtosis ~0-8,
    ratio_db ~-15 a +12, click_rate_hz ~0-18). No se normalizan aqui: model.py
    les pone una BatchNormalization al entrar, que aprende la escala de los
    datos reales en vez de fijarla a mano."""
    audio = load_audio(path)
    audio = pad_or_crop(audio)
    log_mel = log_mel_spectrogram(audio)
    log_mel = tf.expand_dims(log_mel, axis=-1)  # canal para Conv2D

    def _idx(path_tensor):
        return indice_aux(path_tensor.numpy().decode("utf-8"))

    ratio_db, click_rate_hz = tf.py_function(_idx, [path], Tout=[tf.float32, tf.float32])
    ratio_db.set_shape([])
    click_rate_hz.set_shape([])

    aux = tf.stack([clip_kurtosis(audio), ratio_db, click_rate_hz])
    aux.set_shape([N_AUX_FEATURES])

    return log_mel, aux


if __name__ == "__main__":
    from preprocess import describe as _describe
    print(f"N_SAMPLES={N_SAMPLES}  frames_count()={frames_count()}  N_MELS={N_MELS}  N_AUX_FEATURES={N_AUX_FEATURES}")
    print(_describe())
