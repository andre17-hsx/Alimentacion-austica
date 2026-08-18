"""
CNN con backbone compartido y 2 salidas binarias (aireador ON/OFF, eating ON/OFF)
sobre log-mel spectrogram. Implementa la arquitectura de "2 etapas" que elegiste,
pero como un solo modelo entrenado conjuntamente en vez de dos modelos separados:
las dos tareas comparten las capas convolucionales (aprenden juntas que es "ruido
de banda ancha estacionario" vs "click transitorio"), y cada cabeza se especializa
al final.

Pooling temporal en promedio (no en maximo): un click aislado no debe bastar
para marcar "eating" -- lo que distingue comer de actividad esporadica es que
los clicks son CONSTANTES a lo largo del clip, no un evento suelto. Con
max-pooling en el eje de tiempo, un solo click fuerte domina toda su ventana
a traves de las 4 capas de pooling y el promedio final no puede distinguir
"paso una vez" de "paso todo el clip". Promediar en tiempo diluye los eventos
aislados y solo mantiene un valor alto si hay actividad sostenida. En
frecuencia se mantiene el maximo, para conservar el pico espectral
caracteristico del click dentro de cada ventana temporal.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config

import tensorflow as tf

from config import N_MELS
from tf_features import frames_count


def build_model():
    inputs = tf.keras.Input(shape=(frames_count(), N_MELS, 1), name="log_mel_spectrogram")
    x = inputs

    for filters in (16, 32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.AveragePooling2D(pool_size=(4, 1))(x)  # tiempo: promedio (exige constancia)
        x = tf.keras.layers.MaxPooling2D(pool_size=(1, 2))(x)      # frecuencia: maximo (conserva el pico espectral)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    aireador_out = tf.keras.layers.Dense(1, activation="sigmoid", name="aireador")(x)
    eating_out = tf.keras.layers.Dense(1, activation="sigmoid", name="eating")(x)

    model = tf.keras.Model(inputs=inputs, outputs={"aireador": aireador_out, "eating": eating_out})
    return model


if __name__ == "__main__":
    m = build_model()
    m.summary()
