"""
Entrena el modelo de 2 cabezas (aireador ON/OFF, eating ON/OFF) usando los
manifiestos generados por split_dataset.py (splits/train.csv, val.csv).

Uso (desde la raiz del repo): python model/train.py
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config

import tensorflow as tf

from config import MODEL_OUT_DIR, SPLITS_DIR, EPOCHS, LEARNING_RATE, TF_MAX_CPU_THREADS

# Debe fijarse ANTES de cualquier otra operacion de TensorFlow (dataset, modelo, etc.)
if TF_MAX_CPU_THREADS:
    tf.config.threading.set_intra_op_parallelism_threads(TF_MAX_CPU_THREADS)
    tf.config.threading.set_inter_op_parallelism_threads(max(1, TF_MAX_CPU_THREADS // 2))
    print(f"TensorFlow limitado a {TF_MAX_CPU_THREADS} threads intra-op (dejando margen a la VM)")

from dataset import build_dataset
from model import build_model
from preprocess import describe as describe_preprocess


def main():
    # Queda en el log de la corrida: sin esto es facil comparar dos
    # entrenamientos sin recordar cual llevaba el pasa-banda activado.
    print(describe_preprocess())

    train_csv = os.path.join(SPLITS_DIR, "train.csv")
    val_csv = os.path.join(SPLITS_DIR, "val.csv")

    if not os.path.exists(train_csv):
        raise SystemExit(f"No existe {train_csv}. Corre split_dataset.py primero.")

    train_ds, train_rows = build_dataset(train_csv, shuffle=True, weighted=True)
    print(f"train: {len(train_rows)} clips")

    val_ds = None
    if os.path.exists(val_csv):
        val_ds, val_rows = build_dataset(val_csv, shuffle=False, weighted=False)
        print(f"val: {len(val_rows)} clips")
    else:
        print("[aviso] no hay val.csv; se entrena sin validacion (no recomendado, "
              "pero puede pasar si tu dataset real es todavia chico)")

    monitor = "val_loss" if val_ds is not None else "loss"

    model = build_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss={"aireador": "binary_crossentropy", "eating": "binary_crossentropy"},
        metrics={
            "aireador": ["accuracy", tf.keras.metrics.Precision(name="precision"), tf.keras.metrics.Recall(name="recall")],
            "eating": ["accuracy", tf.keras.metrics.Precision(name="precision"), tf.keras.metrics.Recall(name="recall")],
        },
    )
    model.summary()

    os.makedirs(MODEL_OUT_DIR, exist_ok=True)

    class EpochProgress(tf.keras.callbacks.Callback):
        """Imprime una linea de resumen clara por epoca (ademas de la barra de
        progreso de Keras), para que se vea avance aunque la salida este
        redirigida a un log y la barra con \\r no se renderice bien."""
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            pct = 100 * (epoch + 1) / EPOCHS
            resumen = "  ".join(f"{k}={v:.4f}" for k, v in logs.items())
            print(f"[Epoca {epoch + 1}/{EPOCHS}] {pct:.0f}%  {resumen}")

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(MODEL_OUT_DIR, "best_model.keras"),
            monitor=monitor, save_best_only=True,
        ),
        tf.keras.callbacks.EarlyStopping(monitor=monitor, patience=10, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor=monitor, factor=0.5, patience=5),
        tf.keras.callbacks.CSVLogger(os.path.join(MODEL_OUT_DIR, "training_log.csv")),
        EpochProgress(),
    ]

    print(f"\nIniciando entrenamiento: {EPOCHS} epocas maximo (early stopping puede parar antes)\n")
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks, verbose=1)

    final_path = os.path.join(MODEL_OUT_DIR, "final_model.keras")
    model.save(final_path)
    print(f"\nModelo final guardado en {final_path}")
    print(f"Mejor checkpoint (segun {monitor}) en {os.path.join(MODEL_OUT_DIR, 'best_model.keras')}")


if __name__ == "__main__":
    main()
