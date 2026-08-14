"""
Extraccion de features en TensorFlow puro (tf.signal), para usar dentro de un
tf.data pipeline (map en grafo, sin pasar por numpy). Convierte cada clip WAV
en un log-mel spectrogram de tamano fijo: (frames, N_MELS, 1).
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config

import tensorflow as tf

from config import (
    TARGET_SR, N_SAMPLES, STFT_FRAME_LENGTH, STFT_FRAME_STEP,
    N_MELS, MEL_FMIN_HZ, MEL_FMAX_HZ,
)


def frames_count():
    """Numero de frames temporales que produce el STFT para un clip de N_SAMPLES.
    Se usa para declarar el input_shape del modelo (debe ser estatico)."""
    return 1 + (N_SAMPLES - STFT_FRAME_LENGTH) // STFT_FRAME_STEP


def load_audio(path):
    """Lee un WAV mono PCM16/32 y devuelve la forma de onda como float32 en [-1,1]."""
    contents = tf.io.read_file(path)
    audio, _sr = tf.audio.decode_wav(contents, desired_channels=1)
    audio = tf.squeeze(audio, axis=-1)  # (samples,)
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


def extract_features(path):
    """Punto de entrada usado por dataset.py: ruta de wav -> tensor (frames, N_MELS, 1)."""
    audio = load_audio(path)
    audio = pad_or_crop(audio)
    log_mel = log_mel_spectrogram(audio)
    log_mel = tf.expand_dims(log_mel, axis=-1)  # canal para Conv2D
    return log_mel


if __name__ == "__main__":
    print(f"N_SAMPLES={N_SAMPLES}  frames_count()={frames_count()}  N_MELS={N_MELS}")
