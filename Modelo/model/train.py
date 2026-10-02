"""
Entrena el modelo de 2 cabezas (aireador ON/OFF, eating ON/OFF) usando los
manifiestos generados por split_dataset.py (splits/train.csv, val.csv).

Uso (desde la raiz del repo): python model/train.py
"""
import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config

import tensorflow as tf

from config import (MODEL_OUT_DIR, SPLITS_DIR, EPOCHS, LEARNING_RATE, LOSS_WEIGHTS, MONITOR_METRIC,
                    TF_MAX_CPU_THREADS, RANDOM_SEED)

# Semilla fija para que dos corridas con el mismo codigo y los mismos datos den
# resultados comparables. Sin esto, la inicializacion de pesos y el Dropout
# varian corrida a corrida, y una diferencia en las metricas (ej. accuracy
# aireador 98.3% -> 97.3%) no se puede distinguir de un cambio real de codigo.
# set_random_seed cubre Python random, numpy y TF de una sola vez.
# reshuffle_each_iteration=True en dataset.py sigue barajando distinto cada
# EPOCA (correcto, eso es lo que se quiere durante una misma corrida), pero
# con la semilla fija la SECUENCIA de barajados es la misma entre corridas.
tf.keras.utils.set_random_seed(RANDOM_SEED)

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

    # Sin val.csv no existe ninguna metrica val_*, se cae a la loss de train.
    monitor = MONITOR_METRIC if val_ds is not None else "loss"

    model = build_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss={"aireador": "binary_crossentropy", "eating": "binary_crossentropy"},
        loss_weights=LOSS_WEIGHTS,
        metrics={
            "aireador": ["accuracy", tf.keras.metrics.Precision(name="precision"), tf.keras.metrics.Recall(name="recall")],
            "eating": ["accuracy", tf.keras.metrics.Precision(name="precision"), tf.keras.metrics.Recall(name="recall")],
        },
    )
    model.summary()

    os.makedirs(MODEL_OUT_DIR, exist_ok=True)

    # Se declaran una sola vez y se comparten con EpochProgress, para que la
    # paciencia que se REPORTA no pueda quedar desfasada de la que realmente
    # corta el entrenamiento.
    #
    # Hasta sept-2026 eran patience=5 para EarlyStopping Y para
    # ReduceLROnPlateau, sin min_delta. Con la misma paciencia los dos
    # disparaban en la misma epoca: la corrida se cortaba justo cuando el LR
    # iba a bajar, asi que el LR nunca bajo en ninguna corrida. Y como
    # val_loss es ruidoso (0.268 -> 0.657 -> 0.283 en una corrida real), 5
    # epocas de margen se consumian en una mala racha. Ahora: el LR baja tras
    # 3 epocas sin mejora (hay 2-3 reducciones antes de parar), la parada
    # espera 10, y min_delta exige que una "mejora" sea de al menos 0.005 --
    # sin eso, con 10 de paciencia, una bajada de 0.001 por ruido resetea el
    # contador y la corrida se estira 10 epocas persiguiendo nada.
    patience = 10
    patience_lr = 3
    min_delta = 0.005

    class EpochProgress(tf.keras.callbacks.Callback):
        """Una linea compacta por epoca (ademas de la barra de Keras), pensada
        para leerse cuando la salida va a un log y la barra con \\r no se
        renderiza bien.

        Antes se volcaban las 19 claves de `logs` como pares clave=valor: 481
        caracteres por epoca, imposibles de escanear para ver una tendencia. El
        CSVLogger sigue guardando TODO, asi que aca se prioriza lo que sirve
        para decidir en vivo si vale la pena seguir esperando:

        - tiempo por epoca (no esta en `logs`, y es lo que dice cuanto cuesta un
          cambio de preprocesamiento);
        - `mejor ... sin mejora N/patience`, que es el estado del early stopping.
          Sin esto habia que reconstruirlo a ojo cruzando decenas de lineas, y
          val_loss es ruidoso (una corrida real hizo 0.268 -> 0.657 -> 0.283),
          asi que a ojo parece que empeora cuando solo oscila;
        - se muestran las metricas de VALIDACION, no las de train: train corre
          con sample_weights y validacion no, asi que ponerlas lado a lado
          exagera la brecha y se lee como overfitting que no es tal.
        """
        def __init__(self, monitor, patience, min_delta):
            super().__init__()
            self.monitor = monitor
            self.patience = patience
            self.min_delta = min_delta
            self.best = None
            self.best_epoch = None
            self.sin_mejora = 0
            self._t0 = None

        @staticmethod
        def _p(v):
            """Proporciones sin el 0 inicial: .946 en vez de 0.9464. La cuarta
            cifra decimal no cambia ninguna decision y ocupa ancho."""
            return f"{v:.3f}".lstrip("0") if v is not None else "--"

        def on_epoch_begin(self, epoch, logs=None):
            self._t0 = time.perf_counter()
            self._epoch = epoch + 1
            self._pasos = self.params.get("steps") or 0
            # ~10 avisos por epoca. Con verbose=2 Keras no imprime nada hasta
            # que la epoca termina (~16 min), y no se distingue "va lento" de
            # "se colgo" (ver el watcher congelado por QuickEdit en Windows).
            self._cada = max(1, self._pasos // 10)

        def on_train_batch_end(self, batch, logs=None):
            paso = batch + 1
            if paso % self._cada and paso != self._pasos:
                return
            dur = time.perf_counter() - self._t0
            restante = dur / paso * (self._pasos - paso) if self._pasos else 0.0
            loss = (logs or {}).get("loss")
            print(f"    ep{self._epoch} [{paso}/{self._pasos}] {100 * paso / self._pasos:.0f}%"
                  f" | {int(dur // 60)}m{int(dur % 60):02d}s, faltan ~{int(restante // 60)}m"
                  f"{f' | loss {loss:.3f}' if loss is not None else ''}", flush=True)

        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            dur = time.perf_counter() - self._t0 if self._t0 else 0.0
            t = f"{dur:.0f}s" if dur < 100 else f"{int(dur // 60)}m{int(dur % 60):02d}s"

            # Mismo criterio de mejora que EarlyStopping (menor es mejor y por
            # al menos min_delta: el monitor es siempre una loss). OJO:
            # ModelCheckpoint no usa min_delta, asi que best_model.keras puede
            # actualizarse en una epoca que aqui cuenta como "sin mejora".
            actual = logs.get(self.monitor)
            if actual is not None:
                if self.best is None or actual < self.best - self.min_delta:
                    self.best, self.best_epoch, self.sin_mejora = actual, epoch + 1, 0
                else:
                    self.sin_mejora += 1

            partes = [f"[{epoch + 1}/{EPOCHS}] {t}"]

            lr = logs.get("learning_rate")
            if lr is not None:
                partes.append(f"lr={lr:.1e}")

            # Prefijo de las metricas por cabeza: validacion si la hay.
            pref = "val_" if "val_loss" in logs else ""
            if pref:
                # Las dos losses de val por separado: la suma (val_loss) ya no
                # decide nada y mezclaba la cabeza inestable con la critica.
                partes.append(f"loss {logs['loss']:.3f}->val aire {logs.get('val_aireador_loss', float('nan')):.3f}"
                              f" eat {logs.get('val_eating_loss', float('nan')):.3f}")
            else:
                partes.append(f"loss {logs.get('loss', float('nan')):.3f}")

            for cabeza, etiqueta in (("aireador", "aire"), ("eating", "eat")):
                partes.append(
                    f"{etiqueta} acc {self._p(logs.get(pref + cabeza + '_accuracy'))}"
                    f" P {self._p(logs.get(pref + cabeza + '_precision'))}"
                    f" R {self._p(logs.get(pref + cabeza + '_recall'))}"
                )

            if self.best is not None:
                partes.append(f"mejor {self.best:.3f} (ep{self.best_epoch})"
                              f" sin mejora {self.sin_mejora}/{self.patience}")

            print(" | ".join(partes))

    callbacks = [
        # mode="min" explicito en TODOS los callbacks: Keras solo infiere la
        # direccion para nombres que conoce ("val_loss", "*acc*"); con
        # val_eating_loss lanza ValueError al final de la epoca 1, es decir,
        # despues de 16 min de entrenamiento.
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(MODEL_OUT_DIR, "best_model.keras"),
            monitor=monitor, mode="min", save_best_only=True,
        ),
    ]
    if val_ds is not None and monitor != "val_eating_loss":
        # Segundo checkpoint por la cabeza de EATING, que es la que decide la
        # alimentacion. Con monitor=val_loss (aireador + eating) las dos cabezas
        # tocan su mejor punto en epocas distintas: en la corrida 10 eating
        # mejoro en la epoca 8 (0.151 vs 0.156 de la 3) pero aireador se
        # disparaba, val_loss subia y esos pesos no se guardaban. Antes aqui
        # iba best_aireador.keras; se quito porque aireador solo tiene que ser
        # aceptable (en el Monitor solo cambia la etiqueta mostrada) y eating
        # es la que tiene que ser precisa.
        callbacks.append(tf.keras.callbacks.ModelCheckpoint(
            os.path.join(MODEL_OUT_DIR, "best_eating.keras"),
            monitor="val_eating_loss", mode="min", save_best_only=True,
        ))
    callbacks += [
        # restore_best_weights=False a proposito: con True, fit() recargaba los
        # pesos de la mejor epoca antes de terminar y final_model.keras quedaba
        # IGUAL a best_model.keras -- el modelo de la ultima epoca no existia en
        # disco. Y val_loss es muy ruidoso (una corrida real: 2.2, 1.5, 3.3,
        # 0.7, 0.9, 2.1, 2.9...), asi que "mejor epoca" puede ser una temprana
        # a medio entrenar (paso: epoca 4 de 14, con 95% en train). Ahora salen
        # dos modelos por corrida y evaluate.py se corre sobre ambos.
        tf.keras.callbacks.EarlyStopping(monitor=monitor, mode="min", patience=patience, min_delta=min_delta,
                                         restore_best_weights=False),
        tf.keras.callbacks.ReduceLROnPlateau(monitor=monitor, mode="min", factor=0.5, patience=patience_lr,
                                             min_delta=min_delta),
        tf.keras.callbacks.CSVLogger(os.path.join(MODEL_OUT_DIR, "training_log.csv")),
        EpochProgress(monitor, patience, min_delta),
    ]

    print(f"\nIniciando entrenamiento: {EPOCHS} epocas maximo (early stopping puede parar antes)\n")
    # verbose=2: una linea por epoca en vez de la barra por paso, que en un log
    # o una consola de Windows se vuelve miles de caracteres ilegibles.
    # EpochProgress ya imprime el resumen util.
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks, verbose=2)

    final_path = os.path.join(MODEL_OUT_DIR, "final_model.keras")
    model.save(final_path)
    print(f"\nModelo de la ULTIMA epoca guardado en {final_path}")
    print(f"Mejor checkpoint (segun {monitor}) en {os.path.join(MODEL_OUT_DIR, 'best_model.keras')}")
    if val_ds is not None and monitor != "val_eating_loss":
        print(f"Mejor checkpoint de eating (segun val_eating_loss) en "
              f"{os.path.join(MODEL_OUT_DIR, 'best_eating.keras')}")
    print("Son modelos distintos: evalua con evaluate.py --model final|best|best_eating")


if __name__ == "__main__":
    main()
