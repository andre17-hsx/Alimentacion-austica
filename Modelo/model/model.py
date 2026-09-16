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
from aux_features import AUX_NAMES, N_AUX_AIREADOR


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
    # BatchNormalization sobre las auxiliares porque tienen escalas muy
    # distintas (log1p-kurtosis ~0-8, ratio_db ~-15 a +12, click_rate_hz ~0-18,
    # aireador_db ~-20 a 0) y sin normalizar la de mayor magnitud dominaria
    # el gradiente de la capa densa. Una sola BN compartida; cada cabeza toma
    # de ahi las columnas que le tocan.
    aux = tf.keras.layers.BatchNormalization(name="aux_norm")(aux_input)

    # Cabeza de aireador: embedding del CNN + kurtosis y click_rate_hz. Hasta
    # sept-2026 iba SOLO con el CNN (daba 99.5%) y no se le pasaban aux porque
    # ratio_db, metida por una Dense compartida, la habia empeorado (ver
    # arriba). Se le dan aux propias tras un reentrenamiento en que aprendio
    # "fondo tranquilo = ON" al entrar sesiones con aireador debil. kurtosis y
    # click_rate_hz van para que pueda descontar "energia alta pero con clicks
    # = masticacion, no aireador" (la tabla por sesion mostro que los clicks
    # contaminan la banda). ratio_db NO: es la que la empeoro, y es pregunta
    # de eating.
    #
    # aireador_db (columna 0) se calcula y se cachea pero NO entra a ninguna
    # cabeza, por eso el corte empieza en 1. Se probo dos veces en sept-2026:
    # absoluta, la cabeza de eating la uso como huella de sesion (colapso en
    # val); relativa a la potencia total, la cabeza de aireador colapso en val
    # (P .53 R 1.00 en la epoca 2): el aireador se distingue por NIVEL en
    # 700-4000 Hz, y dividir por la potencia total borra el nivel. Se deja en
    # la cache para diagnosticos y para poder volver a probarla (absoluta, solo
    # aqui) cambiando este slice, sin recalcular la cache.
    assert AUX_NAMES[:N_AUX_AIREADOR] == ("aireador_db", "kurtosis", "click_rate_hz")
    aux_a = aux[:, 1:N_AUX_AIREADOR]
    a = tf.keras.layers.Concatenate()([x, aux_a])
    a = tf.keras.layers.Dense(32, activation="relu", name="aireador_dense")(a)
    a = tf.keras.layers.Dropout(0.3)(a)
    aireador_out = tf.keras.layers.Dense(1, activation="sigmoid", name="aireador")(a)

    # Cabeza de eating: embedding del CNN + kurtosis, click_rate_hz y ratio_db
    # del clip, las VECINO_AUX_NAMES de cada uno de sus N_VECINOS clips
    # anteriores y n_vecinos (ver aux_features.MODEL_AUX_NAMES). Esas tres son
    # los contrastes que separan eating de repose; los vecinos le dan contexto
    # temporal para que un pico aislado no valga lo mismo que actividad
    # sostenida.
    # aireador_db NO entra aqui (es la columna 0, por eso el corte [:, 1:]).
    # La primera corrida con vecinos (sept-2026) se la daba x3 (clip + 2
    # vecinos) y colapso en val: era absoluta y su dispersion entre sesiones
    # (std 4.3 dB por ganancia del hidrofono) igualaba el salto eating-repose
    # dentro de una sesion, y en regimen ON la clase explicaba 0% de su
    # varianza -- la cabeza la usaba como huella de sesion
    # (diagnose_aux_session_fingerprint.py). "En que regimen estoy" ya lo
    # decide la cabeza de aireador; eating no lo necesita como numero crudo.
    # click_rate_hz reemplazo a pct_active (validado con holdout real que
    # generaliza mucho mejor -- ver el comentario de INTENSITY_THRESHOLDS en
    # config.py); el analisis de la regresion arriba se hizo con pct_active,
    # pero el mecanismo (competencia entre cabezas por una capa compartida)
    # es el mismo motivo por el que las cabezas quedaron separadas.
    assert AUX_NAMES[0] == "aireador_db"
    aux_e = aux[:, 1:]
    e = tf.keras.layers.Concatenate()([x, aux_e])
    e = tf.keras.layers.Dense(64, activation="relu", name="eating_dense")(e)
    e = tf.keras.layers.Dropout(0.3)(e)
    eating_out = tf.keras.layers.Dense(1, activation="sigmoid", name="eating")(e)

    model = tf.keras.Model(inputs=[spec_input, aux_input], outputs={"aireador": aireador_out, "eating": eating_out})
    return model


if __name__ == "__main__":
    m = build_model()
    m.summary()
