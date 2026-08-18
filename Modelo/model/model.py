"""
CNN con backbone compartido y 2 salidas binarias (aireador ON/OFF, eating ON/OFF)
sobre log-mel spectrogram. Implementa la arquitectura de "2 etapas" que elegiste,
pero como un solo modelo entrenado conjuntamente en vez de dos modelos separados:
las dos tareas comparten las capas convolucionales (aprenden juntas que es "ruido
de banda ancha estacionario" vs "click transitorio"), y cada cabeza se especializa
al final.

Pooling temporal: los primeros 3 bloques usan MAXIMO en tiempo (necesario --
un click dura solo 2-4 frames en la resolucion fina de las primeras capas;
promediar ahi lo diluye/borra antes de que la red pueda aprender a
reconocerlo). Solo el ULTIMO bloque usa PROMEDIO en tiempo: en esa etapa cada
frame ya representa ~3s de audio, y ahi si tiene sentido exigir actividad
SOSTENIDA en esa ventana en vez de un pico aislado -- que es lo que distingue
"eating" real de un click suelto de actividad esporadica. (Primer intento:
promediar en tiempo desde el primer bloque -- fallo, colapso el modelo a
predecir "eating" en ~95% de todo, porque borro la senal del click antes de
que hubiera nada que aprender.) En frecuencia se mantiene siempre el maximo,
para conservar el pico espectral caracteristico del click.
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

    filters_list = (16, 32, 64, 128)
    for i, filters in enumerate(filters_list):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        if i < len(filters_list) - 1:
            # bloques tempranos: resolucion temporal fina, un click dura pocos
            # frames -- max-pooling para no perder esa señal transitoria.
            x = tf.keras.layers.MaxPooling2D(pool_size=(4, 2))(x)
        else:
            # ultimo bloque: cada frame ya representa ~3s de audio. Promedio en
            # tiempo (exige constancia) + maximo en frecuencia (pico espectral).
            x = tf.keras.layers.AveragePooling2D(pool_size=(4, 1))(x)
            x = tf.keras.layers.MaxPooling2D(pool_size=(1, 2))(x)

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
