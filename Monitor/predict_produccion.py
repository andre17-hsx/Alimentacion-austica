"""
Inferencia con el modelo que hoy esta en PRODUCCION (repo de Jordi,
cnn-embeddings-aquafeeder-audio-receiver), para poder compararlo con el nuestro
sobre los mismos clips con comparar_modelos.py.

Se pasa la CARPETA de artefactos, no el .keras suelto, igual que la carga
produccion (src/app/services/audio_classifier_service.py):

    <carpeta>/shrimp_classifier_model.keras
    <carpeta>/model_config.json

La referencia es focusrite v5 (src/ml_artifacts/focusrite/, identico a
focusrite-7-17kHz-cnn-v5.0).

El preprocesamiento replica paso a paso el de produccion. Cualquier diferencia
aqui (otra libreria de mel, otro filtro, 30 s en vez de 25) haria que midieramos
un modelo distinto del que corre en produccion:

    1. librosa.load(sr=44100, mono=True, duration=25)        -> solo los primeros 25 s
       (domain/audio_ia/processor.py: apply_bandpass_filter)
    2. Butterworth orden 6 pasa-banda 7-17 kHz, sosfilt (causal, no filtfilt)
    3. sin normalizacion de amplitud (NORMALIZE_AUDIO = False)
    4. librosa.feature.melspectrogram con n_mels/n_fft/hop/f_min/f_max de
       model_config.json (escala Slaney, power 2: los defaults de librosa)
    5. librosa.power_to_db(ref=np.max)                       -> 0 dB en el maximo del clip
       (domain/audio_cnn/spectrogram.py)
    6. softmax de 3 clases, argmax sin umbral (_predict_cnn)

Por eso usa librosa (y no nuestro tf_features): la escala mel de librosa (Slaney)
no es la de tf.signal (HTK), y aproximarla seria inventar un front-end que
produccion no tiene. librosa solo hace falta para este script:
    pip install librosa==0.11.0     (la version de su requirements.txt)

Salida compatible con predict.Clasificador, con una diferencia de significado:
este modelo no tiene cabeza de aireador. `p_aireador` es la probabilidad de la
clase Repose_Aireation, no p(aireador encendido). Y como produccion decide por
argmax y no por umbrales, la etiqueta viene ya hecha en `clase`.
"""
import json
import os

from predict import ErrorDeAudio, _configurar_hilos

# domain/audio_ia/config.py del repo de produccion. No van en model_config.json:
# produccion los toma de su config de dominio, asi que se copian aqui.
SAMPLE_RATE = 44100
AUDIO_DURATION_SEC = 25
FILTER_LOW_HZ = 7000
FILTER_HIGH_HZ = 17000
FILTER_ORDER = 6

MODEL_FILENAME = "shrimp_classifier_model.keras"
MODEL_CONFIG_FILENAME = "model_config.json"

# Orden del LabelEncoder (alfabetico), leido de focusrite/label_encoder.pkl.
# No se carga el .pkl para no depender de scikit-learn solo por esto.
CLASES = ("Eating", "Repose", "Repose_Aireation")

# Clase de produccion -> nuestra etiqueta (las de clasificacion.BINARIO_A_ETIQUETA).
# eating_aireation no existe en este modelo.
CLASE_A_ETIQUETA = {
    "Eating": "eating",
    "Repose": "repose",
    "Repose_Aireation": "repose_aireation",
}


def es_carpeta_de_produccion(ruta):
    """True si `ruta` es una carpeta de artefactos de produccion (y no un .keras nuestro)."""
    return os.path.isdir(ruta) and os.path.exists(os.path.join(ruta, MODEL_CONFIG_FILENAME))


class ClasificadorProduccion:
    """Mismo uso que predict.Clasificador: una instancia por proceso, predecir() por clip."""

    def __init__(self, carpeta):
        _configurar_hilos()
        import tensorflow as tf
        try:
            import librosa  # noqa: F401  (se valida aqui, no al llegar el primer wav)
        except ImportError as e:
            raise RuntimeError(
                "El modelo de produccion necesita librosa para reproducir su "
                "preprocesamiento: pip install librosa==0.11.0") from e

        with open(os.path.join(carpeta, MODEL_CONFIG_FILENAME), encoding="utf-8") as fh:
            self.cfg = json.load(fh)
        if self.cfg.get("model_type") != "cnn":
            raise RuntimeError(
                f"{carpeta} es un modelo '{self.cfg.get('model_type')}'; "
                "este adaptador solo reproduce el camino CNN de produccion.")

        self.model_path = os.path.join(carpeta, MODEL_FILENAME)
        self.model = tf.keras.models.load_model(self.model_path)
        self._verificar_compatibilidad()

    def _verificar_compatibilidad(self):
        """La forma de entrada del .keras tiene que coincidir con lo que produce
        el front-end: si no, los parametros copiados arriba no son los suyos."""
        frames = 1 + (SAMPLE_RATE * AUDIO_DURATION_SEC) // self.cfg["hop_length"]
        esperado = (self.cfg["n_mels"], frames, 1)
        real = tuple(int(d) for d in self.model.inputs[0].shape[1:])
        if real != esperado:
            raise RuntimeError(
                f"El modelo espera una entrada {real} pero el front-end produce "
                f"{esperado}. Revisar SAMPLE_RATE/AUDIO_DURATION_SEC contra el repo de produccion.")
        salidas = int(self.model.outputs[0].shape[-1])
        if salidas != len(CLASES):
            raise RuntimeError(
                f"El modelo tiene {salidas} salidas y CLASES tiene {len(CLASES)}.")

    def espectrograma(self, wav_path):
        """Pasos 1-5 del docstring del modulo: wav -> (n_mels, frames, 1) en dB."""
        import librosa
        import numpy as np
        from scipy import signal

        y, _ = librosa.load(wav_path, mono=True, duration=AUDIO_DURATION_SEC, sr=SAMPLE_RATE)
        nyquist = SAMPLE_RATE / 2
        sos = signal.butter(N=FILTER_ORDER,
                            Wn=[FILTER_LOW_HZ / nyquist, FILTER_HIGH_HZ / nyquist],
                            btype="bandpass", analog=False, output="sos")
        y = signal.sosfilt(sos, y)

        mel = librosa.feature.melspectrogram(
            y=y, sr=SAMPLE_RATE,
            n_fft=self.cfg["n_fft"], hop_length=self.cfg["hop_length"],
            n_mels=self.cfg["n_mels"],
            fmin=self.cfg.get("f_min", 0.0), fmax=self.cfg.get("f_max", None))
        mel_db = librosa.power_to_db(mel, ref=np.max)
        return mel_db[..., np.newaxis]

    def predecir(self, wav_path):
        """Ruta de un wav -> {"p_eating", "p_aireador", "clase", "probs"}.

        A diferencia de nuestro modelo, las probabilidades SI suman 1 (softmax).
        Produccion no recorta ni rellena en inferencia: un clip de menos de 25 s
        llega al modelo con menos frames, y aqui se deja pasar igual."""
        try:
            spec = self.espectrograma(wav_path)
        except Exception as e:
            raise ErrorDeAudio(str(e)) from e

        salida = self.model.predict(spec[None, ...], verbose=0)[0]
        probs = {c: float(p) for c, p in zip(CLASES, salida)}
        ganadora = CLASES[int(salida.argmax())]
        return {
            "p_eating": probs["Eating"],
            "p_aireador": probs["Repose_Aireation"],
            "clase": CLASE_A_ETIQUETA[ganadora],
            "probs": probs,
        }


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        raise SystemExit("Uso: python predict_produccion.py <carpeta_artefactos> <wav> [mas_wavs...]")

    clf = ClasificadorProduccion(sys.argv[1])
    print(f"Modelo cargado: {clf.model_path}\n")
    for ruta in sys.argv[2:]:
        try:
            r = clf.predecir(ruta)
        except ErrorDeAudio as e:
            print(f"{os.path.basename(ruta):55s}  ERROR: {e}")
            continue
        detalle = "  ".join(f"{c}={p*100:5.1f}%" for c, p in r["probs"].items())
        print(f"{os.path.basename(ruta):55s}  {detalle}  -> {r['clase']}")
