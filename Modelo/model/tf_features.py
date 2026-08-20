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
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config/audio_io

import numpy as np
import tensorflow as tf

from config import (
    TARGET_SR, N_SAMPLES, STFT_FRAME_LENGTH, STFT_FRAME_STEP,
    N_MELS, MEL_FMIN_HZ, MEL_FMAX_HZ,
)
from audio_io import load_wav as _load_wav_np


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
    pipeline de tf.data."""
    def _load(path_tensor):
        path_str = path_tensor.numpy().decode("utf-8")
        data, _sr = _load_wav_np(path_str)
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


N_AUX_FEATURES = 1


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
    tensor (N_AUX_FEATURES,)."""
    audio = load_audio(path)
    audio = pad_or_crop(audio)
    log_mel = log_mel_spectrogram(audio)
    log_mel = tf.expand_dims(log_mel, axis=-1)  # canal para Conv2D

    aux = tf.stack([clip_kurtosis(audio)])
    aux.set_shape([N_AUX_FEATURES])

    return log_mel, aux


if __name__ == "__main__":
    print(f"N_SAMPLES={N_SAMPLES}  frames_count()={frames_count()}  N_MELS={N_MELS}  N_AUX_FEATURES={N_AUX_FEATURES}")
