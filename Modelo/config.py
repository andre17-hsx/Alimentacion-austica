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
AIREADOR_BAND_HZ = (700, 8000)
AIREADOR_WIN_S = 1.0
AIREADOR_HOP_S = 0.5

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
MEL_FMIN_HZ = 500.0    # sube de 50 a 500Hz: la banda <700Hz es donde vive el ruido
                        # ambiental/de agua no discriminante (mismo motivo por el que
                        # AIREADOR_BAND_HZ empieza en 700Hz). Confirmado con un caso real:
                        # un falso positivo de eating (prob=0.97) resulto ser una hinchazon
                        # sostenida de energia en banda baja (<1kHz, ~9s), no clicks -- muy
                        # distinto del patron ancho de banda (0-12kHz) del eating real.
                        # Se deja margen de 200Hz por debajo de 700 por si el borde de un
                        # click real todavia tiene algo de energia ahi.
MEL_FMAX_HZ = 20000.0   # debe ser < TARGET_SR/2 (22050)

# Bajado de 16 a 8: tu servidor ya tiene 72% de RAM en uso (solo ~4.5GB libres),
# asi que priorizamos no arriesgar esa memoria por sobre velocidad de entrenamiento.
# Si el smoke test muestra RAM sobrando, puedes subirlo.
BATCH_SIZE = 8
EPOCHS = 60
LEARNING_RATE = 1e-3

MODEL_OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trained_model")
SPLITS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "splits")

# --- Limitar uso de CPU ---
# Tu servidor tiene solo 4 nucleos logicos (sin hyperthreading) y ahi mismo
# corre la VM Linux de produccion (clasificacion en tiempo real + API). Es un
# margen muy justo: dejamos 2 nucleos para TensorFlow y 2 libres para el host
# + la VM. Si notas que la API/clasificacion en tiempo real se pone lenta
# durante el entrenamiento, baja esto a 1.
TF_MAX_CPU_THREADS = 2
