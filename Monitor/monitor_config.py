"""
Configuracion del monitor de produccion (watcher + dashboard).

A diferencia de ../Modelo/config.py (que es la configuracion de ENTRENAMIENTO y
no se toca), aqui vive solo lo que necesita la etapa de puesta en marcha:
donde vigilar audios, como conectarse a MySQL y con que umbrales interpretar
las salidas del modelo.

Los valores sensibles (credenciales de MySQL) NO viven aqui: se leen del
archivo .env, que esta en .gitignore. Copia .env.example a .env y editalo.

El archivo se llama monitor_config.py y no config.py a proposito: los modulos
de ../Modelo/ hacen "from config import ..." esperando SU config de
entrenamiento, y un config.py aqui les llegaria primero por sys.path,
rompiendo la extraccion de features.
"""
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_HERE)


def _load_dotenv():
    """Lee .env a os.environ sin depender de python-dotenv.

    Son 15 lineas y nos ahorra una dependencia mas que instalar en un servidor
    donde ya cuesta trabajo tener el entorno de TensorFlow sano. Las variables
    que ya existen en el entorno real ganan sobre las del archivo, para poder
    sobreescribir en la linea de comandos sin editar el .env.
    """
    path = os.path.join(_HERE, ".env")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            os.environ.setdefault(key, value)


_load_dotenv()


def _env(name, default):
    value = os.environ.get(name, "")
    return value if value else default


def _env_int(name, default):
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def _env_float(name, default):
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


# --- Rutas ---
# Raiz de los audios en el servidor. Debajo cuelga el arbol ano/mes/dia/hidrofono,
# pero el watcher recorre de forma recursiva: no depende de ese formato exacto.
AUDIO_ROOT = _env("AUDIO_ROOT", r"C:\Users\Administrador\configs\Audios")

# Modelo entrenado. Por defecto el checkpoint ganador que ya esta en el repo.
MODEL_PATH = _env("MODEL_PATH", os.path.join(_REPO_ROOT, "Modelo", "trained_model", "best_model.keras"))

# Extensiones de audio que el watcher considera.
AUDIO_EXTENSIONS = (".wav",)

# Duracion de cada clip en segundos. La usa el grafico de linea de tiempo para
# saber que ancho darle a cada franja. Coincide con CLIP_DURATION_S de
# ../Modelo/config.py, que es la ventana con la que se entreno el modelo.
CLIP_DURACION_S = _env_int("CLIP_DURACION_S", 30)

# --- Hidrofonos ---
# Son exactamente dos y el dashboard muestra una tabla por cada uno.
HIDROFONOS = ("38", "44")

# --- Umbrales de clasificacion ---
# El modelo tiene 2 cabezas sigmoides independientes; estos umbrales son los que
# convierten esas 2 probabilidades en una etiqueta de 4 clases. 0.5 es el valor
# neutro con el que se entreno y con el que mide ../Modelo/model/evaluate.py.
# Cuando se calibren de verdad, cambiarlos aqui y recalcular la columna
# `clasificacion` con: python reclasificar.py
UMBRAL_EATING = _env_float("UMBRAL_EATING", 0.5)
UMBRAL_AIREADOR = _env_float("UMBRAL_AIREADOR", 0.5)

# --- Watcher ---
INTERVALO_POLLING_S = _env_int("INTERVALO_POLLING_S", 15)
LOG_PATH = _env("LOG_PATH", os.path.join(_HERE, "logs", "watcher.log"))

# --- Dashboard ---
DASHBOARD_HOST = _env("DASHBOARD_HOST", "0.0.0.0")
DASHBOARD_PORT = _env_int("DASHBOARD_PORT", 5000)
# Cada cuanto la pagina vuelve a pedir datos al backend (segundos).
DASHBOARD_REFRESH_S = _env_int("DASHBOARD_REFRESH_S", 20)
# Cuantas filas por pagina al abrir el dashboard.
DASHBOARD_POR_PAGINA = _env_int("DASHBOARD_POR_PAGINA", 50)
# Opciones del selector "mostrar N audios".
DASHBOARD_OPCIONES_PAGINA = (25, 50, 100, 200)
# Tope duro de filas por peticion. Protege al servidor de que alguien pida
# ?por_pagina=999999 y se traiga el historico entero de un dia en una sola
# respuesta.
DASHBOARD_MAX_FILAS = _env_int("DASHBOARD_MAX_FILAS", 500)

# --- MySQL ---
MYSQL = {
    "host": _env("MYSQL_HOST", "localhost"),
    "port": _env_int("MYSQL_PORT", 3306),
    "user": _env("MYSQL_USER", "root"),
    "password": _env("MYSQL_PASSWORD", ""),
    "database": _env("MYSQL_DATABASE", "alimentacion_acustica"),
}

# --- CPU ---
# El servidor tiene 4 nucleos logicos compartidos con la VM de produccion.
# Se reusa el mismo limite que usa el entrenamiento (../Modelo/config.py).
TF_MAX_CPU_THREADS = _env_int("TF_MAX_CPU_THREADS", 2)
