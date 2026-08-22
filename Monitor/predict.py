"""
Inferencia de un clip suelto con el modelo entrenado.

Hasta ahora el repo solo sabia clasificar en lote desde un CSV de splits
(../Modelo/model/evaluate.py). Esto es la pieza que faltaba para produccion:
un archivo -> dos probabilidades.

No reimplementa nada del preprocesamiento: reusa extract_features() de
../Modelo/model/tf_features.py, que es exactamente lo que se uso para entrenar.
Cualquier divergencia aqui haria que las predicciones en produccion no
coincidieran con lo que mide evaluate.py.

El modelo tiene DOS entradas (verificado en el grafo del .keras):
    log_mel_spectrogram  (1291, 128, 1)
    aux_features         (N_AUX_FEATURES,) -> kurtosis (log1p), ratio_db y
                                              pct_active del indice de intensidad

El numero de features auxiliares lo define tf_features.N_AUX_FEATURES, no se
fija aqui: si cambia, el checkpoint viejo deja de servir y el Clasificador
avisa al arrancar en vez de fallar con un error de shape al llegar el primer
wav (ver _verificar_compatibilidad).
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_HERE)
# El pipeline de entrenamiento importa "config", "audio_io" y "tf_features" como
# modulos planos, asi que hay que exponer ambas carpetas en sys.path.
#
# Por eso la configuracion de esta carpeta se llama monitor_config.py y no
# config.py: si se llamara config.py, se quedaria con el nombre "config" en
# sys.modules y tf_features.py recibiria NUESTRO config (sin TARGET_SR, N_MELS,
# etc.) en vez del de entrenamiento, rompiendo la extraccion de features.
sys.path.append(os.path.join(_REPO_ROOT, "Modelo"))
sys.path.append(os.path.join(_REPO_ROOT, "Modelo", "model"))

from monitor_config import MODEL_PATH, TF_MAX_CPU_THREADS


def _configurar_hilos():
    """Limita los hilos de TF ANTES de que se inicialice el runtime.

    El servidor tiene 4 nucleos logicos y ahi mismo corre la VM de produccion.
    Sin este limite, una inferencia puede dejar sin CPU al resto del sistema."""
    import tensorflow as tf
    try:
        tf.config.threading.set_intra_op_parallelism_threads(TF_MAX_CPU_THREADS)
        tf.config.threading.set_inter_op_parallelism_threads(TF_MAX_CPU_THREADS)
    except RuntimeError:
        # Ya se inicializo el runtime (ej. otro modulo importo TF antes).
        # No es fatal: solo significa que el limite no se pudo aplicar.
        pass


class ErrorDeAudio(Exception):
    """El wav no se pudo leer o procesar (corrupto, truncado, formato raro).

    Se distingue de un fallo del modelo para que el watcher pueda registrar el
    archivo como 'error' y seguir con el siguiente en vez de morirse."""


class Clasificador:
    """Envuelve el modelo entrenado. Cargarlo cuesta varios segundos y ~1.4 MB
    de pesos mas el grafo, asi que se instancia UNA sola vez por proceso y se
    reusa: nunca un proceso (ni una carga) por archivo."""

    def __init__(self, model_path=None):
        _configurar_hilos()
        import tensorflow as tf

        self._tf = tf
        self.model_path = model_path or MODEL_PATH
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"No existe el modelo en {self.model_path}")
        self.model = tf.keras.models.load_model(self.model_path)
        self._verificar_compatibilidad()

    def _verificar_compatibilidad(self):
        """Falla temprano y con mensaje claro si el modelo guardado espera un
        numero de features auxiliares distinto del que produce tf_features.

        Sin esto, cambiar N_AUX_FEATURES (ej. al agregar ratio_db y pct_active
        al modelo) rompe la clasificacion en produccion con un error de shape
        indescifrable, y solo cuando llega el primer wav -- no al arrancar."""
        from tf_features import N_AUX_FEATURES
        esperado = None
        for entrada in self.model.inputs:
            if "aux" in entrada.name:
                esperado = int(entrada.shape[-1])
                break
        if esperado is not None and esperado != N_AUX_FEATURES:
            raise RuntimeError(
                f"El modelo en {self.model_path} espera {esperado} feature(s) auxiliar(es) "
                f"pero tf_features.py produce {N_AUX_FEATURES}. El checkpoint quedo "
                "desactualizado respecto al codigo: hay que reentrenar "
                "(python model/train.py) antes de usarlo en produccion."
            )

    def predecir(self, wav_path):
        """Ruta de un wav -> {"p_aireador": float, "p_eating": float}.

        Ambos valores son probabilidades crudas e INDEPENDIENTES: no suman 1.
        p_eating es p(hay alimentacion), p_aireador es p(el aireador esta ON)."""
        from tf_features import extract_features  # ../Modelo/model/tf_features.py

        try:
            spec, aux = extract_features(wav_path)
        except Exception as e:
            # extract_features lee el wav via audio_io.load_wav, que lanza
            # RuntimeError con la ruta incluida si el archivo esta corrupto.
            raise ErrorDeAudio(str(e)) from e

        lote = {
            "log_mel_spectrogram": self._tf.expand_dims(spec, axis=0),
            "aux_features": self._tf.expand_dims(aux, axis=0),
        }
        preds = self.model.predict(lote, verbose=0)
        return {
            "p_aireador": float(preds["aireador"].reshape(-1)[0]),
            "p_eating": float(preds["eating"].reshape(-1)[0]),
        }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Uso: python predict.py <ruta_del_wav> [mas_wavs...]")

    from clasificacion import clasificar

    clf = Clasificador()
    print(f"Modelo cargado: {clf.model_path}\n")
    for ruta in sys.argv[1:]:
        try:
            r = clf.predecir(ruta)
        except ErrorDeAudio as e:
            print(f"{os.path.basename(ruta):55s}  ERROR: {e}")
            continue
        etiqueta = clasificar(r["p_aireador"], r["p_eating"])
        print(f"{os.path.basename(ruta):55s}  eating={r['p_eating']*100:5.1f}%  "
              f"aireacion={r['p_aireador']*100:5.1f}%  -> {etiqueta}")
