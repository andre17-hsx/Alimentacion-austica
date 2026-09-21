"""
Verifica que los callbacks de train.py aceptan MONITOR_METRIC SIN entrenar.

Se agrego porque Keras solo infiere la direccion (min/max) para nombres de
metrica que conoce; con "val_eating_loss" y sin mode="min" lanza ValueError
al FINAL de la epoca 1, es decir, tras ~16 minutos de entrenamiento perdidos.
Aqui se construyen los mismos callbacks y se les simula el fin de dos epocas
con logs falsos: si la configuracion esta mal, falla en segundos.

Uso (desde la raiz del repo):
    python tests/test_train_callbacks.py
    python -m pytest tests/test_train_callbacks.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import tensorflow as tf

from config import MONITOR_METRIC


def test_callbacks_aceptan_monitor():
    d = tempfile.mkdtemp()
    cbs = [
        tf.keras.callbacks.ModelCheckpoint(os.path.join(d, "best.keras"),
                                           monitor=MONITOR_METRIC, mode="min", save_best_only=True),
        tf.keras.callbacks.ModelCheckpoint(os.path.join(d, "best_aireador.keras"),
                                           monitor="val_aireador_loss", mode="min", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor=MONITOR_METRIC, mode="min", patience=10, min_delta=0.005),
        tf.keras.callbacks.ReduceLROnPlateau(monitor=MONITOR_METRIC, mode="min", factor=0.5,
                                             patience=3, min_delta=0.005),
    ]
    m = tf.keras.Sequential([tf.keras.Input(shape=(2,)), tf.keras.layers.Dense(1)])
    m.compile(optimizer="adam", loss="mse")

    logs = [
        {"loss": 1.0, "val_loss": 1.0, "val_aireador_loss": 0.6, "val_eating_loss": 0.4},
        {"loss": 0.8, "val_loss": 1.2, "val_aireador_loss": 0.9, "val_eating_loss": 0.3},
    ]
    for c in cbs:
        c.set_model(m)
        c.set_params({"epochs": len(logs), "steps": 1, "verbose": 0})
        c.on_train_begin()
        for i, lg in enumerate(logs):
            c.on_epoch_end(i, lg)
        c.on_train_end()

    assert os.path.exists(os.path.join(d, "best.keras"))
    assert os.path.exists(os.path.join(d, "best_aireador.keras"))
    # Con val_eating_loss bajando (0.4 -> 0.3) EarlyStopping no debe haber parado.
    assert not m.stop_training


if __name__ == "__main__":
    test_callbacks_aceptan_monitor()
    print(f"ok: los callbacks aceptan monitor={MONITOR_METRIC} con mode='min'")
