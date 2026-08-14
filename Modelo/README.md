# Pipeline: detección de "eating" con aireación de fondo

Pipeline de preparación de datos + entrenamiento para extender el modelo acústico de
alimentación de camarón (hidrofonía) con una nueva clase, `eating_aireation`, que
resuelve un problema real detectado en producción.

## El problema

El modelo original clasifica 3 clases (`Eating`, `Repose`, `Repose_aireation`) y funcionaba
bien mientras la aireación de las piscinas se apagaba durante la alimentación acústica. Un
día, por clima, los aireadores se dejaron encendidos durante la alimentación, y el modelo
sobrealimentó: el ruido de banda ancha del aireador (incluyendo transitorios propios del
aireador — splashes, burbujas) se confundió con los clicks de "comer".

## Diagnóstico (resumen)

Analizando espectralmente las 4 clases (espectrogramas, PSD, kurtosis/crest factor):

- El aireador eleva el piso de ruido ~10-15 dB, sobre todo entre 700Hz y 8kHz, y ese piso es
  casi el mismo esté o no comiendo el camarón.
- Los clicks de "eating" siguen presentes en energía absoluta con aireación encendida
  (bandas 3-10kHz comparables a "eating" limpio), pero pierden contraste relativo: la
  kurtosis cae de ~400-700 a ~25-90, el crest factor de ~66-107 a ~44-70.
- **Validado empíricamente**: sumar `Eating + k·Repose_aireation` (k calibrado para igualar
  la energía en banda 700Hz-8kHz observada en clips reales de `eating_aireation`) reproduce
  el PSD real dentro de ~1-3dB. Esto habilita generar datos sintéticos de entrenamiento por
  mezcla aditiva en vez de depender solo de grabaciones reales etiquetadas a mano.

## Arquitectura

Un solo modelo TensorFlow (CNN sobre log-mel spectrogram) con **2 salidas binarias
independientes**: `aireador` (ON/OFF) y `eating` (ON/OFF). Ambas cabezas comparten el mismo
backbone convolucional, que aprende a distinguir "ruido de banda ancha estacionario" de
"click transitorio" una sola vez, y cada cabeza se especializa al final.

```
                    log-mel spectrogram (frames, N_MELS, 1)
                                  │
                    4x [Conv2D → BatchNorm → ReLU → MaxPool]
                                  │
                       GlobalAveragePooling2D → Dense(64)
                                 / \
                    Dense(1, sigmoid)  Dense(1, sigmoid)
                       "aireador"          "eating"
```

Las 4 clases originales se derivan de la combinación de las 2 cabezas:
`eating=0,aireador=0` → Repose · `eating=0,aireador=1` → Repose_aireation ·
`eating=1,aireador=0` → Eating · `eating=1,aireador=1` → Eating_aireation.

### Estrategia de datos (importante)

- **Sintético** (generado por `augment_mix.py`, mezcla aditiva Eating + Repose_aireation) →
  100% al set de **entrenamiento**.
- **Real etiquetado a mano** (carpeta `..._eating_aireation_real`) → 100% reservado a
  **validación/test**, nunca a entrenamiento. Sirve para medir si el modelo generalizado con
  sintético funciona en audio real — no reemplaza la necesidad de etiquetar algo real, solo
  reduce cuánto hace falta etiquetar.

## Estructura del repo

```
pipeline/
├── config.py              # config central: rutas, hiperparametros, hardware
├── audio_io.py             # lectura/escritura WAV, utilidades compartidas
├── data_pipeline/          # preparacion de datos (no requiere TensorFlow)
│   ├── aireador_detector.py   # Etapa A: detector binario aireador ON/OFF
│   ├── denoise.py              # Etapa B: sustraccion espectral / clicks adaptativos
│   ├── augment_mix.py          # Etapa C: genera eating_aireation sintetico
│   └── split_dataset.py        # arma train/val/test sin data leakage
└── model/                   # entrenamiento (requiere TensorFlow)
    ├── tf_features.py          # WAV -> log-mel spectrogram (tf.signal)
    ├── model.py                 # arquitectura CNN de 2 cabezas
    ├── dataset.py                # tf.data.Dataset desde los CSV de split
    ├── sanity_check.py           # verificacion rapida de formas (correr antes de train.py)
    ├── train.py                   # entrenamiento
    └── evaluate.py                 # evaluacion + chequeo critico de falsos positivos
```

## Referencia de archivos

| Archivo | Qué hace | Entrada | Salida |
|---|---|---|---|
| `config.py` | Configuración central: rutas de datos, convención de nombres de hidrófono, hiperparámetros de audio/modelo, límites de CPU/RAM | — | — |
| `audio_io.py` | Lectura/escritura de WAV (mono, PCM16/32), agrupar archivos por hidrófono | rutas `.wav` | arrays numpy / WAV |
| `data_pipeline/aireador_detector.py` | Etapa A: calibra un umbral de energía (banda 700-8kHz) que separa aireador ON/OFF | `ultramix_repose`, `ultramix_repose_aireation` | umbral en dB (impreso en consola) |
| `data_pipeline/denoise.py` | Etapa B (opcional): sustracción espectral para limpiar el ruido del aireador, o detección de clicks con umbral adaptativo | `ultramix_repose_aireation` (perfil de ruido) + clip a limpiar | audio limpio / lista de onsets |
| `data_pipeline/augment_mix.py` | Etapa C: genera `eating_aireation` sintético mezclando aditivamente Eating + Repose_aireation (mismo hidrófono, SNR/offset aleatorios) | `ultramix_eating`, `ultramix_repose_aireation` | WAVs sintéticos + `manifest.csv` de trazabilidad |
| `data_pipeline/split_dataset.py` | Arma `train/val/test` agrupando por sesión (evita data leakage). Sintético → 100% train; real de eating_aireation → solo val/test | carpetas de clase + manifest sintético | `splits/{train,val,test}.csv` |
| `model/tf_features.py` | Convierte un WAV en log-mel spectrogram de tamaño fijo (ventanas STFT de 23ms) | ruta `.wav` | tensor `(frames, N_MELS, 1)` |
| `model/model.py` | Arquitectura CNN: backbone compartido + 2 cabezas binarias (`aireador`, `eating`) | — | `tf.keras.Model` |
| `model/dataset.py` | Arma `tf.data.Dataset` desde los CSV de split, con balanceo de clases por peso inverso de frecuencia | `splits/*.csv` | dataset de (espectrograma, etiquetas) |
| `model/sanity_check.py` | Verificación rápida de formas/tipos antes de entrenar (segundos, no entrena) | 1 clip de ejemplo | reporte en consola |
| `model/train.py` | Entrena el modelo (early stopping, checkpoint del mejor modelo, log CSV) | `splits/train.csv`, `splits/val.csv` | `trained_model/best_model.keras`, `final_model.keras` |
| `model/evaluate.py` | Evalúa en val/test; reporta explícitamente la tasa de falsos positivos de "eating" durante `repose_aireation` (el bug que motivó este pipeline) | `trained_model/best_model.keras` + `splits/*.csv` | reporte en consola |

## Setup

Requiere **Python 3.12** (o 3.10/3.11) — TensorFlow no tiene wheel para 3.14 todavía.

```bash
py -3.12 -m pip install -r requirements.txt
```

Edita `config.py` antes de correr nada: `ROOT_DIR` apunta a tu carpeta de audio local
(estructura `<ROOT_DIR>/<clase>/*.wav`, con el id de hidrófono como prefijo del nombre de
archivo, ej. `38test_...wav`). También revisa la sección de hardware al final del archivo
(`TF_MAX_CPU_THREADS`, `BATCH_SIZE`) y ajústala a tu servidor si compartes CPU/RAM con otro
proceso (ej. una VM de producción).

## Uso (en orden)

```bash
# 1. Sanidad del detector de aireador (rapido, sin generar nada)
py -3.12 data_pipeline/aireador_detector.py

# 2. Generar eating_aireation sintetico (mezcla aditiva)
py -3.12 data_pipeline/augment_mix.py --n-per-hydrophone 300

# 3. (en paralelo) etiquetar a mano audio real de eating_aireation
#    y colocarlo en la carpeta configurada en CLASS_EATING_AIREATION_REAL

# 4. Construir splits train/val/test (sintetico -> train, real -> val/test)
py -3.12 data_pipeline/split_dataset.py

# 5. Verificacion rapida de formas/tipos (SIEMPRE antes de entrenar)
py -3.12 model/sanity_check.py

# 6. Entrenar (esto puede tardar; considera una corrida chica primero con
#    EPOCHS reducido en config.py para medir tiempo/impacto en el servidor)
py -3.12 model/train.py

# 7. Evaluar — revisa especialmente la tasa de falsos positivos de "eating"
#    durante repose_aireation: es el chequeo directo del bug que motivo este pipeline
py -3.12 model/evaluate.py
```

## Notas

- `config.py` tiene rutas absolutas específicas del servidor donde se desarrolló esto —
  edítalas para tu propio entorno antes de correr nada.
- Los `.gitignore` excluyen audio (`*.wav`), splits generados y el modelo entrenado — este
  repo es solo código, el dataset y los artefactos de entrenamiento no se versionan aquí.
- Si compartes hardware con otro servicio (ver `TF_MAX_CPU_THREADS`/`BATCH_SIZE` en
  `config.py`), corre siempre una prueba chica y monitorea CPU/RAM antes de lanzar un
  entrenamiento largo sin supervisión.
