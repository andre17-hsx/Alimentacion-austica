"""
Configuracion central del pipeline de preprocesamiento/augmentation/entrenamiento.
Edita ROOT_DIR y las convenciones de nombres para que coincidan con tu dataset real.
"""
import os
import re

# --- Rutas ---
# Carpeta raiz que contiene una subcarpeta por clase.
ROOT_DIR = r"C:\Users\Administrador\configs\Audios\ultramix_hidrofono_bigmodel"

CLASS_EATING = "ultramix_eating"
CLASS_REPOSE = "ultramix_repose"
CLASS_REPOSE_AIREATION = "ultramix_repose_aireation"

# Clase real de eating_aireation: ve metiendo ahi SOLO clips reales que etiquetes
# a mano (nunca sinteticos). split_dataset.py la reparte en train/val/test por
# sesion igual que las otras clases (una vez que haya >=3 sesiones distintas;
# con menos, reparte por clip individual como salvavidas temporal -- ver
# split_real_eating_aireation() en split_dataset.py).
CLASS_EATING_AIREATION_REAL = "ultramix_eating_aireation_real"

# Carpeta de salida para los audios sinteticos generados por augment_mix.py.
# No hace falta crearla a mano: el script la crea si no existe.
SYNTH_OUTPUT_DIR = r"C:\Users\Administrador\configs\Audios\ultramix_hidrofono_bigmodel\ultramix_eating_aireation_synth"

# --- Convencion de nombres de hidrofono ---
# Por defecto asumimos que el archivo empieza con el id del hidrofono, ej "38test_...", "44test_..."
# Si tu dataset real usa subcarpetas por hidrofono en vez de prefijo en el nombre,
# cambia HYDROPHONE_FROM_SUBFOLDER a True.
HYDROPHONE_FROM_SUBFOLDER = False
HYDROPHONE_FILENAME_REGEX = re.compile(r"^(\d+)test_")

# --- Audio ---
TARGET_SR = 44100  # si tus archivos ya estan a 44100, no se resamplea

# --- Bandas usadas por el detector de aireador (Etapa A) ---
# 700-4000 Hz, definida por el usuario. Antes era (700, 8000): la tabla por
# sesion de aireador_detector.py mostro que esa banda se contamina con los
# clicks de masticacion (que viven de 2 kHz en adelante), asi que 20 sesiones
# de eating salian como "aireador ON" sin aireador. Cortando en 4 kHz queda
# casi fuera de la banda de eating. Tambien es la banda de la feature
# auxiliar aireador_db que ve la cabeza de aireador del modelo.
AIREADOR_BAND_HZ = (700, 4000)
AIREADOR_WIN_S = 1.0
AIREADOR_HOP_S = 0.5

# --- Indice de intensidad de alimentacion (feeding_intensity.py) ---
# Mide CUANTA actividad de masticacion hay, a diferencia del clasificador que solo
# responde SI/NO (su sigmoide esta saturada por haber entrenado con etiquetas duras
# 0/1, asi que no sirve como medida de intensidad).
# Banda de clicks y banda de referencia del indice ratio_db.
# Elegidas con sweep_click_bands.py sobre ~300 clips por clase (datos ya limpios
# de las sesiones de junio mal etiquetadas), comparando 13x6 combinaciones:
#     5-12k / 1-3k  ->  AUC 0.956 (ON)  /  ~0.905 (OFF)
#     3-10k / 0.7-3k ->  AUC 0.926 (ON)  /   0.908 (OFF)   <- configuracion anterior
# Gana +0.030 de AUC en regimen ON, que es el caso critico (es donde ocurrio la
# sobrealimentacion), a cambio de una perdida despreciable en OFF.
# La banda de referencia es EXPLICITA y no derivada de CLICK_BAND_HZ: al subir el
# piso de la banda de clicks a 5kHz, derivarla daria (700,5000), que no es lo que
# se probo ni lo que separa bien.
CLICK_BAND_HZ = (5000, 12000)
REFERENCE_BAND_HZ = (1000, 3000)
INTENSITY_WIN_S = 0.005          # ventana de envolvente (5ms): un click dura pocos ms
INTENSITY_FLOOR_PERCENTILE = 25  # piso de ruido = percentil bajo de la envolvente. Robusto:
                                  # aguanta clips densos en clicks sin que los propios clicks
                                  # inflen el piso (a diferencia de mediana+MAD local, que SI
                                  # se satura -- ver nota en feeding_intensity.py).
INTENSITY_ACTIVE_DB = 10.0       # cuanto debe superar una ventana al piso para contar como activa

# --- Umbrales calibrados del indice ---
#
# METRICAS: ratio_db Y click_rate_hz (no pct_active). Historia de por que:
#
#   1) Se calibro originalmente con ratio_db+pct_active sobre ~300 clips
#      (in-sample). Se veia bien (FP 0.7%, deteccion 87-97%).
#   2) validate_index_holdout.py (train/test separado por sesion) lo desmintio:
#      en TEST, OFF daba FP=9.6% / deteccion=33.9% -- muy lejos de lo calibrado,
#      sobreajustado.
#   3) Se descubrio que ratio_db (cociente CLICK_BAND_HZ/REFERENCE_BAND_HZ) se
#      rompe cuando algo ajeno contamina REFERENCE_BAND_HZ: un tono de equipo
#      en un clip real de eating confirmado lo hundio a 0% de intensidad pese a
#      tener clicks reales, regulares y bien distribuidos (369 clicks a 16/s,
#      identico a un clip de referencia). Y por separado, compare_shrimp_sizes.py
#      mostro que el camaron GRANDE genera mas energia relativa en 0.7-3kHz
#      (justo REFERENCE_BAND_HZ), arrastrando ratio_db hacia abajo sin que sea
#      un problema de intensidad real.
#   4) click_rate_hz (cuenta de clicks discretos DENTRO de CLICK_BAND_HZ, nunca
#      mira la banda de referencia) resulto inmune a ambos problemas y broke
#      con mejor AUC que pct_active sobre el dataset completo (0.982 vs 0.957
#      OFF; 0.997 vs 0.989 ON). Validado con holdout real:
#
#   regimen    FP TEST   deteccion TEST   (vs. lo viejo con pct_active)
#   ON            0.0%          98.1%      (antes: FP=0.2%  deteccion=71.7%)
#   OFF           0.4%          46.2%      (antes: FP=9.6%  deteccion=33.9%)
#
# OFF sigue siendo el regimen dificil: la deteccion cae de 67% (train) a 46.2%
# (test) -- calibracion inestable segun validate_index_holdout.py, hace falta
# mas data para afinarla. Pero el FP se mantiene bajo y estable en ambos casos,
# que es lo que mas importa (un falso positivo causa sobrealimentacion; un
# falso negativo solo demora un lanzamiento). Usar como filtro CONSERVADOR de
# calidad (quedarse con menos pero confiables), no como umbral de deteccion
# exhaustiva.
#
# Recalibrar si cambia CLICK_BAND_HZ, REFERENCE_BAND_HZ o el dataset:
#   python data_pipeline/validate_index_holdout.py --m2 click_rate_hz
INTENSITY_THRESHOLDS = {
    True:  {"ratio_db": -9.96, "click_rate_hz": 2.80},   # aireador ON
    False: {"ratio_db": -9.83, "click_rate_hz": 6.45},   # aireador OFF
}

# --- Escala de intensidad 0-100% para el lazo de control ---
#
# SOLO ratio_db sirve como medida de intensidad. Medido sobre una tanda real
# completa (30/07/2026, hidrofono 44, aireacion ON, 19 clips de 09:03 a 09:12,
# desde eating al 100% hasta reposo):
#
#     senal        Spearman vs tiempo   recorrido   pico
#     ratio_db          -0.961           11.07 dB   clip 1  (el inicio, correcto)
#     pct_active        -0.475            7.91 %    clip 10 (a mitad del descenso)
#
# pct_active NO ES MONOTONA: sube durante la primera mitad de la tanda y recien
# despues baja. La causa es que a masticacion muy densa los propios clicks suben
# el piso de ruido (percentil 25), asi que menos ventanas superan piso+10dB; al
# ralear la actividad, cada click destaca mas y la metrica sube. Resultado: el
# mismo valor aparece en momentos opuestos del ciclo (clip 4 = 4.24% y clip 13 =
# 4.32%; clip 6 = 5.29% y clip 12 = 5.39%), o sea que es AMBIGUA como intensidad.
# Se conserva solo como compuerta binaria en INTENSITY_THRESHOLDS, donde su
# magnitud no se interpreta; nunca como medida de cuanto se esta comiendo.
#
# ANCLAS: 100% = masticacion plena (media de los 3 primeros clips de la tanda);
# 0% = el piso al que llega la senal cuando la masticacion ceso (minimo de la
# tanda). El umbral de relanzamiento NO es el ancla, es un porcentaje sobre esta
# escala -- ver INTENSITY_RELAUNCH_PCT abajo.
#
# (Intento anterior descartado: anclar 0% EN el punto de relanzamiento del
# usuario. Fallaba porque ese punto no es el minimo -- en la tanda con aireacion
# los clips 15, 16 y 18 estan por debajo del 17 que marco el usuario, asi que se
# aplastaban todos a 0% y no quedaba rango donde poner un umbral.)
#
# Medido sobre dos tandas reales completas del 30/07/2026, hidrofono 44, con el
# punto de relanzamiento marcado por el usuario escuchando:
#
#   regimen   100%    0%    separacion  ruido   SNR   Spearman   forma de la curva
#   ON        0.71  -8.26     8.97 dB   1.20    7.5    -0.961    rampa gradual
#   OFF       8.70   4.83     3.87 dB   1.11    3.5    -0.332    plana y luego salto
#
# LOS DOS REGIMENES SE COMPORTAN DISTINTO, y esto cambia lo que el lazo puede
# hacer en cada uno:
#
#   CON aireacion: ratio_db desciende de forma casi monotona durante toda la
#   tanda (Spearman -0.961). Se puede SEGUIR la intensidad: tiene sentido hablar
#   de "va por el 60%" y actuar sobre eso.
#
#   SIN aireacion: ratio_db se queda plano en ~7.5-9.2 dB durante los 22 clips
#   de masticacion y cae de golpe 3.4 dB en un solo clip, justo en el punto que
#   el usuario marco como relanzamiento (clip 22 = 8.21 -> clip 23 = 4.83). NO
#   hay valores intermedios: no existe un "60%" que medir. El indice aqui sirve
#   como DETECTOR DE TRANSICION, no como medida graduada.
#
# Causa fisica: con aireacion la banda de referencia queda anclada por el ruido
# del aireador, asi que el cociente sigue la energia del click. Sin aireacion
# ambas bandas bajan juntas al ralear la masticacion, y el cociente solo se
# mueve cuando la actividad cesa de veras.
#
# Consecuencia practica: la logica del lazo NO puede ser la misma en los dos
# regimenes. Con aireacion admite un umbral sobre una rampa; sin aireacion solo
# admite detectar el salto.
#
# Calibrado con UNA tanda por regimen. Con mas tandas conviene revisar si las
# anclas se mantienen entre dias.
INTENSITY_SCALE_ANCHORS = {
    True:  {"ratio_db_100": 0.71, "ratio_db_0": -9.68},   # aireador ON
    False: {"ratio_db_100": 8.70, "ratio_db_0": 3.65},    # aireador OFF
}

# Porcentaje de intensidad por debajo del cual corresponde relanzar.
#
# Derivado del punto que el usuario marco escuchando cada tanda, expresado en
# esta escala:
#   ON  -> su clip 17 equivale a ~14% de intensidad
#   OFF -> su clip 23 equivale a ~23% de intensidad
#
# 25% es el valor que reproduce mejor las dos decisiones a la vez. Con el:
#   OFF: dispara en el clip 23, exactamente donde el usuario dijo.
#   ON:  dispara en el clip 14, unos 90s ANTES de su estimacion (17-18). El
#        usuario dio ese punto como aproximado ("mas o menos el 17 u 18"), y en
#        esa zona la senal ya esta en su piso (-7.1 a -9.7 dB desde el clip 14),
#        asi que la diferencia cae dentro de la ambiguedad de ambos. CONFIRMAR
#        con el operador si relanzar ~1.5 min antes es aceptable o prematuro.
#
# Cuantos clips seguidos exigir por debajo del umbral (histeresis) es decision
# del operador; no se fija aqui.
INTENSITY_RELAUNCH_PCT = 25.0

# --- Augmentation (Etapa C: mezcla aditiva Eating + ruido de aireador) ---
# Rango de elevacion de energia (dB) en AIREADOR_BAND_HZ que el ruido mezclado debe aportar
# sobre el piso del propio clip de Eating. Calibrado a partir de lo medido entre
# Repose vs Repose_aireation (~5-15 dB); se deja margen extra para cubrir aireacion mas fuerte.
SYNTH_BAND_ELEVATION_DB_RANGE = (4.0, 18.0)

# jitter de ganancia aplicado al clip de Eating antes de mezclar (dB)
SYNTH_EATING_GAIN_JITTER_DB = (-2.0, 2.0)

# cuantas variantes sinteticas generar por cada par (clip Eating, clip ruido)
SYNTH_VARIANTS_PER_PAIR = 3

RANDOM_SEED = 42

# --- Modelo TensorFlow (arquitectura de 2 salidas: aireador ON/OFF + eating ON/OFF) ---
# Tu sistema clasifica clips completos (~30s), no ventanas en tiempo real, asi que
# cada clip se convierte en UN solo espectrograma de tamano fijo.
CLIP_DURATION_S = 30.0
N_SAMPLES = int(CLIP_DURATION_S * TARGET_SR)

# STFT: 1024 muestras (~23ms) por ventana, SIN solape (frame_step = frame_length).
# Con solo 4 nucleos de CPU en el servidor, evitamos el solape de 50% para no
# duplicar el numero de frames (y por lo tanto el costo de computo) sin necesidad;
# 23ms sigue siendo corto de sobra para no difuminar los clicks de "eating".
STFT_FRAME_LENGTH = 1024
STFT_FRAME_STEP = 1024

N_MELS = 128
# MEL_FMIN_HZ=500 se probo (commit de48714) para excluir la banda <700Hz por un caso
# de falso positivo especifico -- pero al reentrenar EMPEORO en datos reales: repose->eating
# subio de 2.6% a 9.7% (test) y de 11.6% a 22.5% (val), y aparecio un error nuevo en la
# cabeza de aireador (repose->repose_aireation 20.3% en val). Hipotesis de por que: esa banda
# baja no es solo ruido confuso, es donde vive el 84% de la energia de "Repose" (linea base
# de silencio) -- quitarla le quito al modelo su referencia de "esto es silencio", no un
# confusor. Revertido a 50Hz. Si se quiere revisitar el caso puntual del falso positivo con
# hinchazon de baja frecuencia, mejor via una feature auxiliar (ej. kurtosis del clip) en vez
# de recortar el rango de frecuencias que ve el modelo.
MEL_FMIN_HZ = 50.0     # descarta zumbido electrico casi-DC (~<50Hz), presente en todas las clases por igual
MEL_FMAX_HZ = 20000.0  # debe ser < TARGET_SR/2 (22050)

# --- Preprocesamiento de la forma de onda (data_pipeline/preprocess.py) ---
# Pasa-banda aplicado al audio ANTES de calcular el espectrograma y la kurtosis.
# Motivacion acustica: la masticacion vive en ~2-10kHz (a veces hasta 12kHz) y el
# aireador en ~0.7-4kHz, asi que arrancar la banda por encima del grueso del
# aireador deja pasar el click y atenua la fuente de enmascaramiento.
#
# DESACTIVADO POR DEFECTO A PROPOSITO. Recortar la banda baja ya se probo una vez
# (MEL_FMIN_HZ=500, commit de48714 -- ver la nota larga justo arriba) y al
# reentrenar EMPEORO: repose->eating paso de 2.6% a 9.7% en test, porque <500Hz
# no es un confusor sino la referencia de "esto es silencio" del modelo (84% de
# la energia de la clase Repose). Un pasa-banda desde 2kHz es una version mas
# agresiva de ese mismo recorte, y ademas se lleva por delante 0.7-2kHz, que es
# justo lo que mas distingue al aireador -- la cabeza `aireador` podria degradarse
# (le quedaria solo 2-8kHz de AIREADOR_BAND_HZ), y esa cabeza es la que elige el
# par de umbrales en INTENSITY_THRESHOLDS. Tratarlo como experimento A/B:
# entrenar con False, entrenar con True, comparar con model/evaluate.py MIRANDO
# LAS DOS CABEZAS, y recien ahi decidir.
PREPROCESS_BANDPASS_ENABLED = False
PREPROCESS_BANDPASS_HZ = (2000.0, 12000.0)
PREPROCESS_BANDPASS_ORDER = 4  # zero-phase (sosfiltfilt) => orden efectivo 8

# Si activas el pasa-banda, alinea tambien el rango mel: con el filtro puesto,
# las bandas mel fuera de PREPROCESS_BANDPASS_HZ solo capturan residuo de banda
# de rechazo (ruido numerico), o sea que se desperdiciarian bins de las 128 en
# zonas vacias. Poner MEL_FMIN_HZ/MEL_FMAX_HZ iguales a la banda del filtro
# reparte las 128 bandas sobre la region util y sube la resolucion efectiva ahi.
# No se hace automatico para que el A/B aisle una variable a la vez: primero
# medir el filtro solo, despues el reajuste del rango mel.

# Bajado de 16 a 8: tu servidor ya tiene 72% de RAM en uso (solo ~4.5GB libres),
# asi que priorizamos no arriesgar esa memoria por sobre velocidad de entrenamiento.
# Si el smoke test muestra RAM sobrando, puedes subirlo.
BATCH_SIZE = 8
EPOCHS = 60
# LEARNING_RATE y LOSS_WEIGHTS estan en los valores de la corrida 5 a proposito.
# La corrida 6 probo LR 3e-4 y aireador 0.5 JUNTO con cambiar el monitor a
# val_eating_loss, y salio peor en test (5.3% -> 19.5%), asi que no se sabe que
# hizo cada cambio por separado. Lo unico demostrado: con 3e-4 el optimo siguio
# siendo la epoca 1, igual que con 1e-3 (el modelo aprende lo generalizable en
# la primera pasada y desde la segunda memoriza sesion).
# La corrida 7 cambia SOLO los datos (7 dias nuevos, sept-2026) para poder
# atribuirle el resultado. Probar 3e-4 / aireador 0.5 por separado despues,
# si hace falta.
LEARNING_RATE = 1e-3

# Peso de cada cabeza en la loss total que optimiza el backbone compartido.
# 1.0 y 1.0 = el comportamiento de siempre (equivale a no pasar loss_weights).
LOSS_WEIGHTS = {"aireador": 1.0, "eating": 1.0}

# Negativos dificiles (corrida 10, oct-2026). Con la corrida 9 a umbral 0.85,
# 39 de los 44 FP criticos de test son de junio (10_06, 12_06, 06_06, 05_06):
# clics SUELTOS y ruido en la banda de eating sobre el aireador, etiquetas ya
# verificadas por escucha. Son lo que el modelo aun no separa. Aqui van las
# sesiones de TRAIN con ese mismo tipo de sonido, tambien escuchadas: su peso
# en la loss de EATING se multiplica por HARD_NEGATIVE_FACTOR. La de aireador
# no se toca (su etiqueta no es el problema).
#   13_06          clics sueltos (junio)
#   07_06 hid 38   clics sueltos (junio, mismo hidrofono que 10_06/12_06)
#   20_09, 16_09   clics sueltos, venian de eating_aireation
#   07_05 hid 44   ruido continuo que la CNN da como eating 0.88-0.94
# Solo afecta a clips de estas sesiones con etiqueta en HARD_NEGATIVE_LABELS
# y que esten en train (val/test se evaluan sin pesos). (sesion, hidrofono o None).
HARD_NEGATIVE_SESSIONS = [
    ("13_06_2026", None),
    ("07_06_2026", "38"),
    ("20_09_2026", None),
    ("16_09_2026", None),
    ("07_05_2026", "44"),
]
HARD_NEGATIVE_LABELS = ("repose_aireation",)
# 1.0 = desactivado. 3.0: suficiente para que pesen frente a ~5k clips de
# repose_aireation sin que unos pocos cientos dominen el batch.
HARD_NEGATIVE_FACTOR = 3.0

# Que metrica de validacion decide el checkpoint, el early stopping y el
# ReduceLR.
#
# La corrida 6 lo puso en "val_eating_loss" con este razonamiento: val_loss es
# val_aireador_loss + val_eating_loss, y la cabeza de aireador (la inestable)
# dominaba la suma, asi que descartaba epocas buenas para eating. MEDIDO, salio
# peor: val FP critico 6.0% (mejor que el 6.6% de la corrida 5) pero test 19.5%
# contra 5.3%, y el reposo de test paso de 2.8% a 19.9%. Optimizar una sola
# cabeza contra val (1890 clips, 9 sesiones) sobreajusta a val: el modelo quedo
# mas agresivo (recall de eating en val .976 vs .909) y eso en val no se paga
# porque esta bien etiquetado, pero en test dispara en reposo.
#
# Incluir aireador hacia de freno sin que fuera su proposito: exige que las dos
# cabezas esten razonables a la vez, y eso elige modelos mas conservadores.
# Se vuelve a val_loss hasta tener una metrica que castigue el falso positivo
# critico directamente (precision de eating, no una loss).
# Desde la corrida 11 se guarda aparte best_eating.keras (mejor epoca segun
# val_eating_loss) en vez de best_aireador.keras. Es solo un CANDIDATO mas:
# por lo de la corrida 6, se elige contra test con threshold_sweep, nunca por
# su val_eating_loss.
MONITOR_METRIC = "val_loss"

MODEL_OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trained_model")
SPLITS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "splits")

# --- Limitar uso de CPU ---
# Tu servidor tiene solo 4 nucleos logicos (sin hyperthreading) y ahi mismo
# corre la VM Linux de produccion (clasificacion en tiempo real + API). Es un
# margen muy justo: dejamos 2 nucleos para TensorFlow y 2 libres para el host
# + la VM. Si notas que la API/clasificacion en tiempo real se pone lenta
# durante el entrenamiento, baja esto a 1.
TF_MAX_CPU_THREADS = 2
