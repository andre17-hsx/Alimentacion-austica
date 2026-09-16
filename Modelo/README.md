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
  100% al set de **entrenamiento**. Aporta volumen y variedad de SNR/hidrófono.
- **Real etiquetado a mano** (carpeta `..._eating_aireation_real`) → se reparte en
  **train/val/test por sesión**, igual que las otras 3 clases, en cuanto haya al menos 3
  sesiones distintas etiquetadas (evita data leakage). Con menos de 3 sesiones, se reparte
  por clip individual como salvavidas temporal (`split_dataset.py` avisa cuando pasa esto).
  Empezamos con el real 100% reservado a validación mientras solo teníamos sintético y muy
  poco real; con suficiente volumen real ya vale más la pena que el modelo también aprenda
  de él directamente — el sintético por sí solo no es un sustituto perfecto (validado
  empíricamente: ~1-3dB de diferencia en PSD, pero con distribuciones de kurtosis/crest
  factor distintas).

## Estructura del repo

```
pipeline/
├── config.py              # config central: rutas, hiperparametros, hardware
├── audio_io.py             # lectura/escritura WAV, utilidades compartidas
├── data_pipeline/          # preparacion de datos (no requiere TensorFlow)
│   ├── aireador_detector.py   # Etapa A: detector binario aireador ON/OFF
│   ├── augment_mix.py          # Etapa C: genera eating_aireation sintetico
│   └── split_dataset.py        # arma train/val/test sin data leakage
└── model/                   # entrenamiento (requiere TensorFlow)
    ├── aux_features.py          # las 4 features auxiliares en numpy (unica implementacion)
    ├── tf_features.py          # WAV -> log-mel spectrogram (tf.signal)
    ├── model.py                 # arquitectura CNN de 2 cabezas
    ├── dataset.py                # tf.data.Dataset desde los CSV de split
    ├── sanity_check.py           # verificacion rapida de formas (correr antes de train.py)
    ├── train.py                   # entrenamiento
    ├── evaluate.py                 # evaluacion + chequeo critico de falsos positivos
    └── temporal_metrics.py         # picos aislados, flicker y calibracion (usado por evaluate.py)
```

## Referencia de archivos

| Archivo | Qué hace | Entrada | Salida |
|---|---|---|---|
| `config.py` | Configuración central: rutas de datos, convención de nombres de hidrófono, hiperparámetros de audio/modelo, límites de CPU/RAM | — | — |
| `audio_io.py` | Lectura/escritura de WAV (mono, PCM16/32), agrupar archivos por hidrófono | rutas `.wav` | arrays numpy / WAV |
| `data_pipeline/check_audio_files.py` | Escanea todo el dataset buscando WAVs corruptos/vacíos/truncados (común en datasets grandes de campo). No modifica nada | las 4 carpetas de clase | lista de archivos dañados en consola |
| `data_pipeline/aireador_detector.py` | Etapa A: calibra un umbral de energía (banda 700-8kHz) que separa aireador ON/OFF. Tolera archivos corruptos (los salta) y reporta los clips más "sospechosos" cerca del umbral, para revisarlos a mano | `ultramix_repose`, `ultramix_repose_aireation` | umbral en dB + lista de sospechosos (consola) |
| `data_pipeline/quarantine_repose_outliers.py` | Saca de `Repose` los clips que, al escucharlos, resultaron ser ruido de señal/hardware (no aireación real) — los mueve a una carpeta de cuarentena fuera de las 4 clases, sin borrarlos. Dry-run por defecto, requiere `--apply` | salida de `aireador_detector.py` (recalculada) | archivos movidos a `_descartados_ruido_hidrofono/` |
| `data_pipeline/quarantine_session.py` | Saca de cualquier clase TODOS los clips de una sesión/hidrófono específico (ej. una sesión antigua sin logs, con etiquetado dudoso confirmado por escucha) — los mueve a cuarentena sin borrarlos. Dry-run por defecto, requiere `--apply` | `--class`, `--session`, `--hydrophone` (argumentos) | archivos movidos a `_descartados_sesiones_dudosas/` |
| `data_pipeline/audit_repose_chewing.py` | **Solo lectura.** Audita la clase `Repose` buscando clips con masticación audible (mal etiquetados, ya que `repose` significa silencio real — ver `docs/hallazgos.md`). Barre varias varas derivadas de la clase `eating` y desglosa los marcados por sesión, hidrófono y hora. No filtra por horario ni usa `ratio_db`, a diferencia del script de relabel | `ultramix_repose`, `ultramix_eating` | tabla en consola + CSV opcional (`--out-csv`) |
| `data_pipeline/feeding_intensity.py` | Mide **cuánta** actividad de masticación hay (densidad de clicks 3-10kHz sobre el piso de ruido), a diferencia del clasificador que solo responde sí/no con la sigmoide saturada. Señal graduada para el lazo de control. `--self-test` verifica contra clips de referencia | ruta(s) `.wav` | `pct_active`, `ratio_db`, `prominence_db`, `floor_db` |
| `data_pipeline/validate_intensity_index.py` | Valida/calibra el índice contra todo el dataset etiquetado, **separando por régimen de aireador** (el índice no es comparable entre ON y OFF). Reporta percentiles, AUC y mejor umbral por régimen. Sin TensorFlow | las 4 carpetas de clase | reporte en consola + CSV opcional (`--out-csv`) |
| `data_pipeline/augment_mix.py` | Etapa C: genera `eating_aireation` sintético mezclando aditivamente Eating + Repose_aireation (mismo hidrófono, SNR/offset aleatorios) | `ultramix_eating`, `ultramix_repose_aireation` | WAVs sintéticos + `manifest.csv` de trazabilidad |
| `data_pipeline/split_dataset.py` | Arma `train/val/test` agrupando por sesión (evita data leakage). Sintético → 100% train; real de eating_aireation → train/val/test por sesión (o por clip si hay <3 sesiones) | carpetas de clase + manifest sintético | `splits/{train,val,test}.csv` |
| `data_pipeline/build_aux_cache.py` | Precalcula las 4 features auxiliares de todos los clips de los splits y las guarda en `splits/aux_cache.csv`, para que el entrenamiento no las recalcule en cada época (cada WAV se abría dos veces por muestra). Incremental: solo calcula los clips nuevos. En paralelo, sin TensorFlow | `splits/*.csv` | `splits/aux_cache.csv` |
| `model/aux_features.py` | Única implementación (numpy) de las 4 features auxiliares base, en orden fijo `AUX_NAMES`: `aireador_db` (fracción de la potencia en 700–4000 Hz, relativa a la total), `kurtosis`, `click_rate_hz`, `ratio_db`. Además el **contexto temporal**: `armar_contexto()` concatena las 4 del clip + `click_rate_hz` y `ratio_db` (`VECINO_AUX_NAMES`) de cada uno de sus `N_VECINOS`=2 clips anteriores (mismo hidrófono/sesión, sin hueco > 45 s) + `n_vecinos` → 9 valores, que es lo que entra al modelo. Solo esas dos van de los vecinos: `aireador_db` y `kurtosis` varían más entre sesiones que entre clases y copiadas x3 el modelo memorizaba la sesión. `HistorialVecinos` mantiene eso clip a clip en inferencia | ruta `.wav` | array `(N_AUX_BASE,)` / `(N_AUX_FEATURES,)` |
| `model/tf_features.py` | Convierte un WAV en (log-mel spectrogram de tamaño fijo, features auxiliares). `extract_features()` calcula todo (inferencia); `extract_features_cached()` recibe las aux desde la caché (entrenamiento) | ruta `.wav` | `(tensor (frames, N_MELS, 1), tensor (N_AUX_FEATURES,))` |
| `model/model.py` | Arquitectura CNN de 2 inputs (espectrograma + aux) con backbone compartido + 2 cabezas binarias. La cabeza `aireador` ve `[kurtosis, click_rate_hz]` del clip actual; la cabeza `eating` ve las otras 8 (kurtosis, click_rate_hz, ratio_db del clip + 2 vecinos + contador). `aireador_db` (columna 0) se calcula y cachea pero ninguna cabeza la lee: absoluta era huella de sesión para eating, relativa hizo colapsar a aireador (ver comentario en `model.py`) | — | `tf.keras.Model` |
| `model/dataset.py` | Arma `tf.data.Dataset` desde los CSV de split (input como dict `{log_mel_spectrogram, aux_features}`), con balanceo de clases por peso inverso de frecuencia | `splits/*.csv` | dataset de (dict de inputs, etiquetas) |
| `model/sanity_check.py` | Verificación rápida de formas/tipos antes de entrenar (segundos, no entrena) | 1 clip de ejemplo | reporte en consola |
| `model/train.py` | Entrena el modelo (early stopping, checkpoint del mejor modelo, log CSV) | `splits/train.csv`, `splits/val.csv` | `trained_model/best_model.keras`, `final_model.keras` |
| `model/evaluate.py` | Evalúa en val/test; reporta explícitamente la tasa de falsos positivos de "eating" durante `repose_aireation` (el bug que motivó este pipeline). Al final imprime las métricas temporales y de calibración de `temporal_metrics.py` | `trained_model/best_model.keras` + `splits/*.csv` | reporte en consola |
| `model/temporal_metrics.py` | Métricas que miran la **secuencia** de clips y la **calidad del porcentaje** de eating, no solo el acierto por clip (ver [Métricas temporales](#métricas-temporales-y-de-calibración)). Sin TensorFlow; trabaja sobre probabilidades ya calculadas | probabilidades + filas del split | reporte en consola |
| `model/list_eating_false_positives.py` | Lista los clips específicos de `repose_aireation` clasificados como falso positivo de "eating", ordenados por confianza del modelo, para escucharlos y diagnosticar si el problema es el modelo o el etiquetado | `trained_model/best_model.keras` + `splits/*.csv` | consola + `splits/eating_false_positives_<split>.csv` |
| `model/list_confusion_examples.py` | Generaliza el anterior a cualquier celda de la matriz de confusión (`--true`/`--pred`, cualquiera de las 4 clases), para inspeccionar cualquier tipo de error, no solo falsos positivos de eating | `trained_model/best_model.keras` + `splits/*.csv` | consola + `splits/confusion_<true>_as_<pred>_<split>.csv` |
| `model/analyze_false_positive_sessions.py` | Cruza esa lista de falsos positivos contra la sesión/hidrófono de cada clip, para ver si el error se concentra en pocas sesiones (probable mal etiquetado) o está parejo (probable problema del modelo). No corre el modelo, es instantáneo | `splits/eating_false_positives_<split>.csv` + `splits/<split>.csv` | tabla en consola |
| `model/threshold_sweep.py` | Barre distintos umbrales de decisión (en vez del 0.5 fijo) mostrando el tradeoff entre falsos positivos en `repose_aireation` y recall de eating real, para elegir un punto de operación mejor calibrado sin reentrenar | `trained_model/best_model.keras` + `splits/*.csv` | tabla en consola |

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
# 1. Diagnostico: escanea TODO el dataset buscando wavs corruptos/vacios/truncados
#    (comun en datasets grandes de campo). No modifica nada, solo reporta.
py -3.12 data_pipeline/check_audio_files.py

# 2. Sanidad del detector de aireador (rapido, sin generar nada). Ya tolera
#    archivos corruptos (los salta con aviso) y al final imprime los clips
#    de Repose/Repose_aireation mas "sospechosos" (mas cerca del umbral) para
#    que los escuches y confirmes si estan bien etiquetados.
py -3.12 data_pipeline/aireador_detector.py

# 3. (solo si el paso 2 senalo sospechosos y, al escucharlos, confirmas que
#    son ruido de senal/hardware y no aireacion real) sacalos del dataset de
#    entrenamiento sin borrarlos: se mueven a una carpeta de cuarentena aparte.
py -3.12 data_pipeline/quarantine_repose_outliers.py            # dry-run: solo muestra
py -3.12 data_pipeline/quarantine_repose_outliers.py --apply    # mueve de verdad

# 4. Generar eating_aireation sintetico (mezcla aditiva)
py -3.12 data_pipeline/augment_mix.py --n-per-hydrophone 300

# 5. (en paralelo) etiquetar a mano audio real de eating_aireation
#    y colocarlo en la carpeta configurada en CLASS_EATING_AIREATION_REAL

# 6. Construir splits train/val/test (sintetico -> train, real -> val/test)
py -3.12 data_pipeline/split_dataset.py

# 6b. Precalcular las features auxiliares de los splits (sin TensorFlow, en
#     paralelo). Si se salta, train.py las calcula al vuelo y avisa; con la
#     cache cada epoca abre cada WAV una sola vez. Incremental: volver a
#     correrlo tras agregar sesiones solo calcula las nuevas.
py -3.12 data_pipeline/build_aux_cache.py --workers 4

# 7. Verificacion rapida de formas/tipos (SIEMPRE antes de entrenar)
py -3.12 model/sanity_check.py

# 8. Entrenar (esto puede tardar; considera una corrida chica primero con
#    EPOCHS reducido en config.py para medir tiempo/impacto en el servidor)
py -3.12 model/train.py

# 9. Evaluar — revisa especialmente la tasa de falsos positivos de "eating"
#    durante repose_aireation: es el chequeo directo del bug que motivo este pipeline
py -3.12 model/evaluate.py
```

## Métricas temporales y de calibración

`evaluate.py` mide todo clip a clip con umbral 0.5. Eso no ve dos cosas que sí afectan a la
máquina de estados que consume el porcentaje de eating: si los errores son puntuales o en
bloque, y si el porcentaje es confiable como número. Para eso, al final de cada split se
imprimen:

| Métrica | Qué significa | Qué se busca |
|---|---|---|
| **Picos aislados en repose\*** | Clips con eating ≥ 0.5 cuyos dos vecinos (clip anterior y siguiente, mismo hidrófono, sin hueco) están por debajo. Se reporta como fracción de todos los clips altos en reposo | Un porcentaje alto dice que los falsos positivos son ruido puntual; bajo, que vienen en bloques contiguos (más grave) |
| **Valles aislados en eating\*** | Lo inverso: un clip bajo rodeado de altos dentro de una tanda real de eating | Cerca de 0 %: la señal no se cae en medio de una tanda |
| **Flicker** | Cruces del umbral por minuto dentro de clips de la misma clase | Cuanto más bajo, más estable la señal, aunque el acierto sea el mismo |
| **AUC** | Capacidad de ordenar eating por encima de reposo, independiente del umbral | Cerca de 1 |
| **ECE y tabla de calibración** | Por decil de probabilidad, compara la probabilidad media predicha con la fracción real de eating. ECE es el promedio ponderado de esa diferencia | ECE cerca de 0: "80 %" acierta ~80 % de las veces. Si no, conviene calibrar (temperature scaling) antes de tocar umbrales |

Los picos, valles y flicker solo se cuentan entre clips con la misma etiqueta real, así el
borde entre una tanda y el reposo posterior no cuenta como error. La calibración usa la
etiqueta binaria: las sesiones de forrajeo (eating de baja intensidad) deberían caer en los
deciles bajos y se ven ahí como aparente subconfianza; leerlas con eso en mente.

## Notas

- **Antes de proponer un cambio de bandas, umbrales o preprocesamiento, lee
  [`docs/hallazgos.md`](docs/hallazgos.md)**: es la bitácora de lo que ya se midió y se
  decidió, incluidas varias ideas razonables que se descartaron con datos.
- `config.py` tiene rutas absolutas específicas del servidor donde se desarrolló esto —
  edítalas para tu propio entorno antes de correr nada.
- Los `.gitignore` excluyen audio (`*.wav`), splits generados y el modelo entrenado — este
  repo es solo código, el dataset y los artefactos de entrenamiento no se versionan aquí.
- Si compartes hardware con otro servicio (ver `TF_MAX_CPU_THREADS`/`BATCH_SIZE` en
  `config.py`), corre siempre una prueba chica y monitorea CPU/RAM antes de lanzar un
  entrenamiento largo sin supervisión.
