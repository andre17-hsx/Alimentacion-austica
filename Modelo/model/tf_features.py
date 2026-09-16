"""
Extraccion de features en TensorFlow puro (tf.signal), para usar dentro de un
tf.data pipeline (map en grafo, sin pasar por numpy). Convierte cada clip WAV
en (log-mel spectrogram de tamano fijo, features auxiliares escalares).

Las features auxiliares son estadisticas sobre la forma de onda completa que
el CNN no ve directamente via el espectrograma. Cuales son y por que, en
aux_features_np(); el orden fijo, en AUX_NAMES.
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

    # Se resta la media del clip (un escalar) para quitar el NIVEL absoluto:
    # ganancia del hidrofono y volumen del fondo de ese dia. Sin esto el
    # log-mel lleva la firma de la sesion en las 128 bandas, y la CNN la usa
    # como atajo: memoriza "este nivel = esta etiqueta" en train (97-98%) y en
    # sesiones nuevas rebota epoca a epoca (val aireador .74-.94, eating con
    # recall 1.0 y precision .5-.6 -- corrida 2026-09-17 tras quitar
    # aireador_db de las cabezas). Es la misma huella que tenia aireador_db
    # absoluta, medida por diagnose_aux_session_fingerprint.py, pero en la
    # entrada de la CNN. Los BatchNormalization de las convoluciones no lo
    # arreglan: normalizan sobre el batch, no por clip.
    #
    # Solo la media, no la desviacion: la forma espectral (lo que separa
    # aireador ON/OFF) y el rango dinamico (clicks sobre el piso, lo que
    # separa eating) se conservan. Equivale a lo que click_rate_hz ya hace
    # con el piso del propio clip. Un clip de silencio digital queda en cero.
    log_mel = log_mel - tf.reduce_mean(log_mel)
    return log_mel  # (frames, N_MELS)


# Las auxiliares viven en aux_features.py (numpy puro, sin TF) para que la
# cache se pueda calcular en paralelo. Se reexportan aqui porque model.py,
# sanity_check.py y Monitor/predict.py las importan de este modulo.
from aux_features import (  # noqa: E402,F401
    AUX_NAMES, N_AUX_BASE, N_AUX_FEATURES, MODEL_AUX_NAMES, aux_features_np, armar_contexto,
)


def spectrogram_only(path):
    """Ruta de wav -> tensor (frames, N_MELS, 1). Lo que ve el CNN."""
    audio = load_audio(path)
    audio = pad_or_crop(audio)
    log_mel = log_mel_spectrogram(audio)
    return tf.expand_dims(log_mel, axis=-1)  # canal para Conv2D


def extract_features(path, previos=()):
    """Punto de entrada para inferencia (Monitor/predict.py, sanity_check):
    ruta de wav -> (espectrograma, aux). Espectrograma: tensor
    (frames, N_MELS, 1). Aux: tensor (N_AUX_FEATURES,) en el orden de
    MODEL_AUX_NAMES = las 4 base del clip + click_rate_hz y ratio_db de sus
    vecinos anteriores + n_vecinos (ver aux_features.armar_contexto).

    previos: lista de arrays (N_AUX_BASE,) de los clips anteriores, el mas
    reciente primero. Vacia = sin contexto (se rellena con el propio clip).
    En produccion la mantiene Monitor/predict.py con HistorialVecinos.

    Las auxiliares tienen escalas muy distintas (log1p-kurtosis ~0-8, ratio_db
    ~-15 a +12, click_rate_hz ~0-18, aireador_db ~-20 a 0). No se
    normalizan aqui: model.py les pone una BatchNormalization al entrar, que
    aprende la escala de los datos reales en vez de fijarla a mano.

    Para ENTRENAR, dataset.py usa extract_features_cached(): lee las aux de
    splits/aux_cache.csv (build_aux_cache.py) y solo calcula el espectrograma,
    asi cada wav se abre una vez por muestra en vez de dos."""
    log_mel = spectrogram_only(path)
    previos = [np.asarray(p, dtype=np.float32) for p in previos]

    def _aux(path_tensor):
        base = aux_features_np(path_tensor.numpy().decode("utf-8"))
        return armar_contexto(base, previos)

    aux = tf.py_function(_aux, [path], Tout=tf.float32)
    aux.set_shape([N_AUX_FEATURES])
    return log_mel, aux


def extract_features_cached(path, aux):
    """Igual que extract_features pero con las aux ya calculadas (tensor
    (N_AUX_FEATURES,) float32 que viene del dataset)."""
    log_mel = spectrogram_only(path)
    aux = tf.cast(aux, tf.float32)
    aux.set_shape([N_AUX_FEATURES])
    return log_mel, aux


if __name__ == "__main__":
    from preprocess import describe as _describe
    print(f"N_SAMPLES={N_SAMPLES}  frames_count()={frames_count()}  N_MELS={N_MELS}  N_AUX_FEATURES={N_AUX_FEATURES}")
    print(_describe())
