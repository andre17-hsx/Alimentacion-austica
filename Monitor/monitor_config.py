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
# Carpetas donde buscar audios. El recorrido es recursivo, asi que da igual
# cuantos niveles cuelguen debajo (ano/mes/dia/...) ni como se llamen.
#
# Se admiten tres formas en el .env:
#
#   AUDIO_ROOT=C:\Audios                          una sola raiz
#   AUDIO_ROOTS=C:\Audios38 ; C:\Audios44         varias raices
#   AUDIO_ROOTS=38=C:\Audios38 ; 44=C:\Audios44   varias, diciendo de que
#                                                 hidrofono es cada una
#
# La tercera es la recomendada cuando cada hidrofono tiene su propia carpeta:
# fija el hidrofono por RUTA, sin depender de que el nombre del archivo empiece
# por "38test_" ni de que exista una subcarpeta llamada "38". Si algun dia
# cambia la convencion de nombres, las filas se siguen guardando con el
# hidrofono correcto.
AUDIO_ROOT = _env("AUDIO_ROOT", r"C:\Users\Administrador\configs\Audios")


def _parsear_raices(valor):
    r"""'38=C:\a ; 44=C:\b' -> [("38", "C:\a"), ("44", "C:\b")].

    Sin el prefijo "hid=" el hidrofono queda en None y se deduce del archivo,
    como siempre. Se parte por el PRIMER "=" y solo se toma como id si lo de la
    izquierda parece uno (corto y sin separadores de ruta), para no romper una
    ruta que contenga un "="."""
    raices = []
    for trozo in valor.split(";"):
        trozo = trozo.strip()
        if not trozo:
            continue
        hid, sep, ruta = trozo.partition("=")
        hid = hid.strip()
        if sep and ruta.strip() and len(hid) <= 8 and not any(c in hid for c in "\\/:"):
            raices.append((hid, ruta.strip()))
        else:
            raices.append((None, trozo))
    return raices


_raices_env = _env("AUDIO_ROOTS", "")
# Lista de (hidrofono_fijo | None, ruta). Es lo que consumen watcher y backfill.
AUDIO_ROOTS = _parsear_raices(_raices_env) if _raices_env else [(None, AUDIO_ROOT)]

# Modelo entrenado. Por defecto el checkpoint ganador que ya esta en el repo.
MODEL_PATH = _env("MODEL_PATH", os.path.join(_REPO_ROOT, "Modelo", "trained_model", "best_model.keras"))

# Extensiones de audio que el watcher considera.
AUDIO_EXTENSIONS = (".wav",)

# Fecha (YYYY-MM-DD) a partir de la cual el watcher considera los audios. Los
# grabados ANTES se ignoran por completo: ni se clasifican ni se guardan.
#
# Para que existe: la carpeta de audios acumula el historico entero, y el
# watcher esta para vigilar lo que llega AHORA. Sin un piso, un arbol con meses
# de grabaciones obliga a clasificarlo entero antes de llegar a lo de hoy, y lo
# actual -- lo unico que sirve para vigilar la alimentacion -- queda al final de
# la cola.
#
# Se compara contra la hora de GRABACION (la del nombre del archivo), no contra
# la fecha del filesystem, por la misma razon que backfill: si los audios se
# copiaron al servidor de golpe, todos tendrian mtime de hoy y el piso no
# filtraria nada.
#
# Vacio = sin piso, se considera todo el arbol (el comportamiento de siempre).
# Para cargar lo anterior a esta fecha esta backfill.py, que para eso tiene
# rango de fechas, barra de progreso y --simular.
FECHA_MINIMA = _env("FECHA_MINIMA", "")

# --- Comparacion de modelos ---
# CSV donde comparar_modelos.py deja la prediccion de CADA modelo sobre cada
# clip, y de donde lee la pantalla /comparacion. Es material de trabajo, no del
# sistema de produccion: se puede borrar sin consecuencias (solo obliga a volver
# a correr comparar_modelos.py). La tabla `detecciones` no se toca.
COMPARACIONES_CSV = _env("COMPARACIONES_CSV",
                         os.path.join(_HERE, "comparaciones", "predicciones.csv"))
# Tope de filas por peticion en la pantalla de comparacion, mismo motivo que
# DASHBOARD_MAX_FILAS.
COMPARACION_MAX_FILAS = _env_int("COMPARACION_MAX_FILAS", 500)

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
# 8050 y no 5000: el 5000 lo ocupan a menudo otros servicios (en Windows
# varios instaladores lo reservan, y en macOS lo usa AirPlay).
DASHBOARD_PORT = _env_int("DASHBOARD_PORT", 8050)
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

# Tope de clips que el grafico trae para un dia. Es una red de seguridad contra
# una respuesta gigante, NO un limite operativo: en condiciones normales un
# hidrofono produce ~2880 clips de 30s al dia, asi que no deberia acercarse.
#
# Si se alcanza, el grafico se queda con los clips MAS TEMPRANOS del dia y
# pierde la cola -- por eso /api/grafico devuelve `truncado` y el dashboard lo
# muestra. Antes se recortaba en silencio y parecia que no hubo grabaciones
# despues de cierta hora, que es indistinguible de que el watcher se haya caido.
#
# Si lo alcanzas de verdad, el numero a revisar no es este: son filas duplicadas.
# `uq_ruta` es UNIQUE sobre la RUTA, asi que el mismo clip alcanzado por dos
# rutas distintas (dos raices, D:/ contra UNC) entra dos veces. Comprobacion:
#   SELECT hora_grabacion, hidrofono, COUNT(*) n FROM detecciones
#   GROUP BY hora_grabacion, hidrofono HAVING n > 1 LIMIT 10;
GRAFICO_MAX_CLIPS = _env_int("GRAFICO_MAX_CLIPS", 20000)

# --- Salud del sistema ---
# Cuanto puede pasar sin una deteccion nueva antes de considerar que algo va
# mal (segundos). Lo consulta /api/salud.
#
# El valor por defecto (10 min) es holgado a proposito frente al ritmo real
# (un clip de 30s cada INTERVALO_POLLING_S): un pico de CPU o una pasada lenta
# del watcher no deben disparar una alarma. Lo que si detecta es que el watcher
# murio, que la carpeta de audios dejo de llenarse o que MySQL no responde.
#
# OJO si algun dia la grabacion deja de ser 24/7: en una parada programada
# nocturna este umbral daria "atrasado" toda la noche sin que pase nada malo.
SALUD_MAX_ATRASO_S = _env_int("SALUD_MAX_ATRASO_S", 600)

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
