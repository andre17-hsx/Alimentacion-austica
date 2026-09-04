"""
Acceso a MySQL. Toda consulta del sistema pasa por aqui.

Se usa PyMySQL (driver puro Python) en vez de mysql-connector o mysqlclient:
no necesita compilador ni cliente de MySQL instalado, que es lo que menos
queremos pelear en un servidor Windows que ya tiene el entorno de TensorFlow
armado y funcionando.
"""
import os
import contextlib
from datetime import datetime

import pymysql
from pymysql.cursors import DictCursor

from monitor_config import MYSQL, DASHBOARD_MAX_FILAS


def normalizar_ruta(ruta):
    """Forma canonica de una ruta antes de tocar la BD.

    `ruta` es la clave natural del sistema: uq_ruta es UNIQUE sobre ella y es lo
    que hace que reprocesar un archivo ACTUALICE la fila en vez de duplicarla.
    Pero esa garantia es a nivel de CADENA, y el mismo archivo puede llegar
    escrito de dos formas.

    Caso real que se dio: el watcher recorre AUDIO_ROOT del .env
    (C:\\Users\\...\\Audios, con contrabarras) mientras un backfill se lanzo con
    --raiz "C:/Users/.../Audios/2026/agosto" (con barras). os.scandir conserva
    el separador de la raiz que recibe y solo agrega el suyo al descender, asi
    que el mismo clip quedo como

        C:\\Users\\...\\Audios\\2026\\agosto\\02_08_2026\\38\\clip.wav
        C:/Users/.../Audios/2026/agosto\\02_08_2026\\38\\clip.wav

    Dos cadenas distintas -> el UNIQUE no las relaciona -> fila duplicada. Y las
    filas duplicadas rompen el dashboard de formas nada obvias: duplican el
    conteo del dia (que llega al tope del grafico y le corta la cola), y dejan
    dos clips a la misma hora, lo que fuerza al grafico a modo perfil de forma
    permanente.

    os.path.abspath normaliza separadores y resuelve rutas relativas. NO se usa
    normcase porque en Windows pasa todo a minusculas, y la ruta se muestra en
    el dashboard y se copia al portapapeles: preferimos conservarla legible.
    Queda como residuo el caso de dos grafias que solo difieran en mayusculas."""
    return os.path.abspath(ruta)


@contextlib.contextmanager
def conexion():
    """Conexion de vida corta con commit/rollback automatico.

    Deliberadamente no se mantiene una conexion global viva: el watcher pasa
    minutos sin escribir y MySQL cierra conexiones ociosas (wait_timeout), lo
    que produciria un 'MySQL server has gone away' justo cuando llega el
    primer audio despues de un rato de calma."""
    conn = pymysql.connect(
        host=MYSQL["host"],
        port=MYSQL["port"],
        user=MYSQL["user"],
        password=MYSQL["password"],
        database=MYSQL["database"],
        charset="utf8mb4",
        cursorclass=DictCursor,
        autocommit=False,
    )
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def verificar_conexion():
    """Falla temprano y con un mensaje claro si la BD no esta lista.

    Se llama al arrancar watcher.py y app.py: es mucho mejor morir en el
    arranque que descubrir que la tabla no existe recien cuando llegue el
    primer audio a las 3 de la manana."""
    with conexion() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS n FROM detecciones")
            return cur.fetchone()["n"]


# INSERT idempotente: la clave es UNIQUE KEY uq_ruta. Reprocesar un archivo
# (watcher reiniciado, backfill corrido dos veces) actualiza la fila existente
# en vez de duplicarla, asi que no hay que llevar ningun registro aparte de
# "que archivos ya vi" -- el estado vive en la BD.
_SQL_GUARDAR = """
INSERT INTO detecciones
    (ruta, archivo, hidrofono, hora_grabacion, hora_procesado,
     conf_eating, conf_aireacion, clasificacion, estado, detalle_error)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
ON DUPLICATE KEY UPDATE
    archivo        = VALUES(archivo),
    hidrofono      = VALUES(hidrofono),
    hora_grabacion = VALUES(hora_grabacion),
    hora_procesado = VALUES(hora_procesado),
    conf_eating    = VALUES(conf_eating),
    conf_aireacion = VALUES(conf_aireacion),
    clasificacion  = VALUES(clasificacion),
    estado         = VALUES(estado),
    detalle_error  = VALUES(detalle_error)
"""


def guardar_deteccion(ruta, archivo, hidrofono, hora_grabacion,
                      conf_eating, conf_aireacion, clasificacion,
                      estado="ok", detalle_error=None, conn=None):
    """Inserta (o actualiza) una deteccion.

    `conn` opcional permite reusar una sola conexion en un lote grande
    (backfill.py) en vez de abrir una por archivo."""
    args = (
        # Se normaliza AQUI y no en quien llama: es el unico paso por el que
        # pasan todos los escritores (watcher, backfill, reclasificar), asi que
        # es el unico sitio donde la canonicalizacion no se puede saltar.
        normalizar_ruta(ruta), archivo, hidrofono, hora_grabacion,
        datetime.now().replace(microsecond=0),
        conf_eating, conf_aireacion, clasificacion, estado, detalle_error,
    )
    if conn is not None:
        with conn.cursor() as cur:
            cur.execute(_SQL_GUARDAR, args)
        return
    with conexion() as c:
        with c.cursor() as cur:
            cur.execute(_SQL_GUARDAR, args)


def rutas_registradas(conn=None):
    """Set de rutas ya procesadas. El watcher lo carga UNA vez al arrancar y lo
    mantiene en memoria: consultar la BD por cada archivo de cada pasada seria
    absurdo cuando hay decenas de miles de clips historicos."""
    sql = "SELECT ruta FROM detecciones"
    if conn is not None:
        with conn.cursor() as cur:
            cur.execute(sql)
            return {normalizar_ruta(r["ruta"]) for r in cur.fetchall()}
    with conexion() as c:
        with c.cursor() as cur:
            cur.execute(sql)
            return {normalizar_ruta(r["ruta"]) for r in cur.fetchall()}


def _filtros(hidrofono, desde, hasta):
    """Fragmento WHERE compartido por listar/contar/resumen, para que las tres
    consultas no puedan desincronizarse (que el conteo no coincida con las
    filas mostradas es justo el bug clasico de una tabla paginada)."""
    sql, args = [], []
    if hidrofono:
        sql.append("AND hidrofono = %s")
        args.append(hidrofono)
    if desde:
        sql.append("AND hora_grabacion >= %s")
        args.append(desde)
    if hasta:
        sql.append("AND hora_grabacion < %s")
        args.append(hasta)
    return " ".join(sql), args


def contar_detecciones(hidrofono=None, desde=None, hasta=None):
    """Total de filas que cumplen el filtro. Lo necesita el paginador para saber
    cuantas paginas hay."""
    where, args = _filtros(hidrofono, desde, hasta)
    with conexion() as conn:
        with conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) AS n FROM detecciones WHERE 1=1 {where}", args)
            return cur.fetchone()["n"]


def listar_detecciones(hidrofono=None, desde=None, hasta=None, limite=None, offset=0):
    """Una pagina de filas, mas reciente primero.

    El desempate por `id` en el ORDER BY no es decorativo: varios clips pueden
    compartir el mismo segundo de grabacion, y sin un criterio estable una misma
    fila podria aparecer en dos paginas distintas (o en ninguna)."""
    where, args = _filtros(hidrofono, desde, hasta)
    sql = (
        "SELECT id, ruta, archivo, hidrofono, hora_grabacion, hora_procesado, "
        "       conf_eating, conf_aireacion, clasificacion, estado, detalle_error "
        f"FROM detecciones WHERE 1=1 {where} "
        "ORDER BY hora_grabacion DESC, id DESC "
        "LIMIT %s OFFSET %s"
    )
    args = args + [int(limite or DASHBOARD_MAX_FILAS), max(0, int(offset))]

    with conexion() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, args)
            return cur.fetchall()


def ruta_por_id(fila_id):
    """Ruta del wav de una deteccion, o None si ese id no existe.

    Es la pieza que hace segura la reproduccion de audio: el navegador NUNCA
    manda una ruta, manda un id de fila. Asi no puede pedir un archivo
    arbitrario del servidor por mucho que manipule la URL -- solo puede nombrar
    filas que el propio sistema escribio."""
    with conexion() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT ruta FROM detecciones WHERE id = %s", (int(fila_id),))
            fila = cur.fetchone()
            return fila["ruta"] if fila else None


def listar_para_grafico(hidrofono=None, desde=None, hasta=None, limite=None):
    """Todos los clips de un dia, en orden ascendente, con las columnas minimas
    que necesita el grafico de linea de tiempo.

    Deliberadamente NO paginada: un grafico de la jornada tiene que ver la
    jornada entera, no la pagina que la tabla este mostrando. El volumen esta
    acotado por el propio dominio -- clips de 30s dan como maximo ~2880 por
    hidrofono y por dia -- pero se deja un `limite` como red de seguridad por si
    alguna vez entran clips mas cortos o duplicados.

    OJO con ese limite: al ordenar ASCENDENTE, alcanzarlo descarta la COLA del
    dia, no el principio. El sintoma es un grafico que se corta a media tarde y
    parece que no hubo grabaciones despues -- indistinguible de que el watcher
    se haya caido. Por eso quien llama debe comparar el numero de filas contra
    el limite y avisar; ver `truncado` en app.api_grafico.

    Se piden solo las columnas que el grafico dibuja: traer `ruta` y
    `detalle_error` para miles de filas seria mover kilobytes de texto que nadie
    va a leer."""
    if limite is None:
        from monitor_config import GRAFICO_MAX_CLIPS
        limite = GRAFICO_MAX_CLIPS
    where, args = _filtros(hidrofono, desde, hasta)
    sql = (
        "SELECT archivo, hora_grabacion, conf_eating, conf_aireacion, "
        "       clasificacion, estado "
        f"FROM detecciones WHERE 1=1 {where} "
        "ORDER BY hora_grabacion ASC, id ASC "
        "LIMIT %s"
    )
    with conexion() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, args + [int(limite)])
            return cur.fetchall()


def resumen(hidrofono=None, desde=None, hasta=None):
    """Conteos por clasificacion (cuantos eating, cuantos repose, etc.).

    Hoy no la llama nadie: el dashboard mostraba estas cifras en tarjetas sobre
    la tabla y se quitaron. Se deja porque es la consulta natural para cualquier
    reporte o resumen que se quiera agregar despues, y cuenta sobre todo el
    filtro (no sobre una pagina)."""
    where, args = _filtros(hidrofono, desde, hasta)
    sql = ("SELECT clasificacion, COUNT(*) AS n FROM detecciones "
           f"WHERE estado = 'ok' {where} GROUP BY clasificacion")
    with conexion() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, args)
            return {r["clasificacion"]: r["n"] for r in cur.fetchall()}


def estado_por_hidrofono(desde):
    """Ultima actividad de cada hidrofono desde `desde`. Lo usa /api/salud.

    Se devuelve POR HIDROFONO y no un unico maximo global a proposito: con dos
    equipos, un maximo global sigue pareciendo sano mientras uno de los dos
    lleva horas mudo -- que es justo el fallo que esta consulta tiene que
    detectar.

    Se acota con `desde` para que use idx_hid_hora en vez de recorrer la tabla
    entera, que crece indefinidamente."""
    sql = (
        "SELECT hidrofono, "
        "       MAX(hora_grabacion) AS ultima_grabacion, "
        "       MAX(hora_procesado) AS ultimo_procesado, "
        "       COUNT(*) AS n, "
        "       SUM(estado <> 'ok') AS n_error "
        "FROM detecciones WHERE hora_grabacion >= %s GROUP BY hidrofono"
    )
    with conexion() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (desde,))
            return cur.fetchall()


def fechas_disponibles(limite=90):
    """Dias que tienen al menos una deteccion, para poblar el selector de fecha."""
    with conexion() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT DATE(hora_grabacion) AS dia, COUNT(*) AS n "
                "FROM detecciones GROUP BY dia ORDER BY dia DESC LIMIT %s",
                (int(limite),),
            )
            return cur.fetchall()
