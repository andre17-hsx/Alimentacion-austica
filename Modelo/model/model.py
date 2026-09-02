"""
CNN con backbone compartido y 2 salidas binarias (aireador ON/OFF, eating ON/OFF)
sobre log-mel spectrogram. Implementa la arquitectura de "2 etapas" que elegiste,
pero como un solo modelo entrenado conjuntamente en vez de dos modelos separados:
las dos tareas comparten las capas convolucionales (aprenden juntas que es "ruido
de banda ancha estacionario" vs "click transitorio"), pero DESDE GlobalAveragePooling
en adelante cada cabeza tiene su propia Dense -- no comparten esa capa. Se separaron
tras una regresion real: con una Dense final compartida, agregar ratio_db/pct_active
como aux (pensadas para eating) tambien alimentaba al aireador y lo empeoro (99.5%
-> 98.3% accuracy, repose_aireation->repose de 0.4% a 8.4%). Ver el comentario en
build_model() para el detalle.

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
from tf_features import frames_count, N_AUX_FEATURES


def build_model():
    spec_input = tf.keras.Input(shape=(frames_count(), N_MELS, 1), name="log_mel_spectrogram")
    aux_input = tf.keras.Input(shape=(N_AUX_FEATURES,), name="aux_features")
    x = spec_input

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

    # CABEZAS SEPARADAS a partir de aqui -- ya no comparten una unica Dense.
    #
    # Motivo (regresion real, medida): al agregar ratio_db/pct_active como aux
    # y concatenarlas antes de una Dense(64) compartida por las dos cabezas,
    # repose_aireation->repose subio de 0.4% a 8.4% y la deteccion de eating
    # bajo de 96.6% a 94.4% (mas falsos negativos en eating que no es 100%
    # puro). Con solo kurtosis como aux esto no pasaba -- el aireador daba
    # 99.5%. La diferencia es que ratio_db es, en esencia, "que banda domina
    # el espectro", una pregunta que se solapa con lo que el aireador tiene
    # que decidir; meterla en una capa compartida obliga a esa cabeza a
    # competir por una representacion que no le corresponde.
    #
    # Cabeza de aireador: SOLO el embedding del CNN, igual que en la version
    # que daba 99.5% -- sin aux, no las necesita.
    a = tf.keras.layers.Dense(32, activation="relu", name="aireador_dense")(x)
    a = tf.keras.layers.Dropout(0.3)(a)
    aireador_out = tf.keras.layers.Dense(1, activation="sigmoid", name="aireador")(a)

    # Cabeza de eating: embedding del CNN + las 3 auxiliares. Aqui si tiene
    # sentido: kurtosis, ratio_db y click_rate_hz son justo los contrastes que
    # ayudan a diferenciar eating de repose (ver tf_features.indice_aux).
    # click_rate_hz reemplazo a pct_active (validado con holdout real que
    # generaliza mucho mejor -- ver el comentario de INTENSITY_THRESHOLDS en
    # config.py); el analisis de la regresion arriba se hizo con pct_active,
    # pero el mecanismo (competencia entre cabezas por una capa compartida)
    # es el mismo motivo por el que las cabezas quedaron separadas.
    #
    # BatchNormalization antes de concatenar porque las tres tienen escalas muy
    # distintas (log1p-kurtosis ~0-8, ratio_db ~-15 a +12, click_rate_hz ~0-18) y
    # sin normalizar la de mayor magnitud dominaria el gradiente de la capa densa.
    aux = tf.keras.layers.BatchNormalization(name="aux_norm")(aux_input)
    e = tf.keras.layers.Concatenate()([x, aux])
    e = tf.keras.layers.Dense(64, activation="relu", name="eating_dense")(e)
    e = tf.keras.layers.Dropout(0.3)(e)
    eating_out = tf.keras.layers.Dense(1, activation="sigmoid", name="eating")(e)

    model = tf.keras.Model(inputs=[spec_input, aux_input], outputs={"aireador": aireador_out, "eating": eating_out})
    return model


if __name__ == "__main__":
    m = build_model()
    m.summary()
