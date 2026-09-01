"""
Dashboard web: una tabla de detecciones, con selector de hidrofono y paginacion.

Uso:
    python app.py

IMPORTANTE: este proceso NO importa TensorFlow. Solo lee de MySQL. El modelo
vive unicamente en watcher.py. Es a proposito: el servidor ya anda con la RAM
justa (ver la nota de BATCH_SIZE en ../Modelo/config.py) y no tiene sentido
tener una segunda copia del modelo cargada solo para pintar una tabla.
"""
import os
from datetime import date, datetime, timedelta

from flask import Flask, jsonify, render_template, request, send_file

import db
from monitor_config import (
    DASHBOARD_HOST, DASHBOARD_PORT, DASHBOARD_REFRESH_S, DASHBOARD_MAX_FILAS,
    DASHBOARD_POR_PAGINA, DASHBOARD_OPCIONES_PAGINA, HIDROFONOS,
    CLIP_DURACION_S, UMBRAL_EATING, AUDIO_ROOTS, AUDIO_EXTENSIONS,
    GRAFICO_MAX_CLIPS,
)

app = Flask(__name__)


def _rango_del_dia(dia_str):
    """'YYYY-MM-DD' -> (dia, inicio, fin). Sin argumento o invalido: hoy."""
    try:
        dia = datetime.strptime(dia_str, "%Y-%m-%d").date()
    except (TypeError, ValueError):
        dia = date.today()
    inicio = datetime.combine(dia, datetime.min.time())
    return dia, inicio, inicio + timedelta(days=1)


def _hidrofono_pedido():
    """Hidrofono a mostrar. SIEMPRE devuelve uno de los conocidos.

    No existe una vista "todos": la tabla muestra un hidrofono a la vez, asi que
    un valor ausente o desconocido cae al primero (38) en vez de significar "sin
    filtro". Por eso tampoco hace falta una columna de hidrofono en la tabla."""
    valor = (request.args.get("hidrofono") or "").strip()
    return valor if valor in HIDROFONOS else HIDROFONOS[0]


def _entero(nombre, defecto, minimo, maximo):
    """Lee un entero de la query string y lo acota al rango permitido.

    Se acota en vez de rechazar para que una URL manipulada a mano (o un enlace
    viejo con una pagina que ya no existe) devuelva algo razonable en lugar de
    un error."""
    try:
        valor = int(request.args.get(nombre, defecto))
    except (TypeError, ValueError):
        valor = defecto
    return max(minimo, min(maximo, valor))


@app.route("/")
def dashboard():
    dia, _, _ = _rango_del_dia(request.args.get("dia"))
    return render_template(
        "dashboard.html",
        hidrofonos=HIDROFONOS,
        hidrofono_activo=_hidrofono_pedido(),
        dia=dia.isoformat(),
        refresh_s=DASHBOARD_REFRESH_S,
        por_pagina=DASHBOARD_POR_PAGINA,
        opciones_pagina=DASHBOARD_OPCIONES_PAGINA,
        duracion_clip_s=CLIP_DURACION_S,
        umbral_eating=UMBRAL_EATING,
    )


@app.route("/api/detecciones")
def api_detecciones():
    """Una pagina de detecciones. Lo consume el auto-refresh de la pagina."""
    hidrofono = _hidrofono_pedido()
    dia, desde, hasta = _rango_del_dia(request.args.get("dia"))
    por_pagina = _entero("por_pagina", DASHBOARD_POR_PAGINA, 1, DASHBOARD_MAX_FILAS)
    pagina = _entero("pagina", 1, 1, 10_000_000)

    try:
        total = db.contar_detecciones(hidrofono=hidrofono, desde=desde, hasta=hasta)

        # Si el filtro cambio y la pagina actual quedo fuera de rango (ej.
        # estabas en la pagina 7 y filtraste a un hidrofono con 2 paginas), se
        # devuelve la ultima pagina valida en vez de una tabla vacia.
        total_paginas = max(1, -(-total // por_pagina))  # techo de la division
        pagina = min(pagina, total_paginas)

        filas = db.listar_detecciones(
            hidrofono=hidrofono, desde=desde, hasta=hasta,
            limite=por_pagina, offset=(pagina - 1) * por_pagina)
    except Exception as e:
        # Se devuelve 503 con el mensaje para que la pagina pueda mostrar
        # "sin conexion a la BD" en vez de quedarse en blanco sin explicacion.
        return jsonify({"error": str(e)}), 503

    return jsonify({
        "hidrofono": hidrofono,
        "dia": dia.isoformat(),
        "total": total,
        "pagina": pagina,
        "por_pagina": por_pagina,
        "total_paginas": total_paginas,
        "desde_fila": (pagina - 1) * por_pagina + 1 if total else 0,
        "hasta_fila": min(pagina * por_pagina, total),
        "filas": [{
            "id": f["id"],
            # La ruta viaja solo para poder copiarla al portapapeles. NO se
            # acepta de vuelta: para servir el audio se usa el id (ver
            # /api/audio), asi el navegador nunca puede nombrar un archivo.
            "ruta": f["ruta"],
            "archivo": f["archivo"],
            "hora": f["hora_grabacion"].strftime("%H:%M:%S"),
            "fecha": f["hora_grabacion"].strftime("%Y-%m-%d"),
            "conf_eating": round(f["conf_eating"] * 100, 1),
            "conf_aireacion": round(f["conf_aireacion"] * 100, 1),
            "clasificacion": f["clasificacion"],
            "estado": f["estado"],
            "detalle_error": f["detalle_error"],
        } for f in filas],
    })


@app.route("/api/grafico")
def api_grafico():
    """Todos los clips del dia para la linea de tiempo.

    Endpoint separado del de la tabla a proposito: la tabla esta paginada y el
    grafico no debe estarlo -- una linea de tiempo de "las 50 filas que ahora
    mismo se ven" no dice nada sobre la jornada.

    Devuelve `t` como ISO 8601 en vez de hora suelta: el navegador lo convierte
    a Date sin tener que reparsear formatos, y asi el eje se calcula con
    aritmetica de fechas y no de cadenas."""
    hidrofono = _hidrofono_pedido()
    dia, desde, hasta = _rango_del_dia(request.args.get("dia"))

    try:
        filas = db.listar_para_grafico(hidrofono=hidrofono, desde=desde, hasta=hasta)
    except Exception as e:
        return jsonify({"error": str(e)}), 503

    # Alcanzar el tope descarta la COLA del dia (la consulta ordena ascendente),
    # asi que el grafico se cortaria a media tarde sin distinguirse de "el
    # watcher se cayo". Se informa para que el dashboard lo diga en vez de
    # dejar creer que no hubo grabaciones.
    truncado = len(filas) >= GRAFICO_MAX_CLIPS

    return jsonify({
        "hidrofono": hidrofono,
        "dia": dia.isoformat(),
        "duracion_clip_s": CLIP_DURACION_S,
        "truncado": truncado,
        # El grafico decide con este umbral que porcentaje dibuja y de que
        # color. Va en la respuesta y no incrustado en el JS para que al
        # recalibrarlo (ver reclasificar.py) el grafico se corrija solo, sin
        # tocar la plantilla.
        "umbral_eating": UMBRAL_EATING,
        "clips": [{
            "t": f["hora_grabacion"].isoformat(),
            "hora": f["hora_grabacion"].strftime("%H:%M:%S"),
            "archivo": f["archivo"],
            "conf_eating": round(f["conf_eating"] * 100, 1),
            "conf_aireacion": round(f["conf_aireacion"] * 100, 1),
            "clasificacion": f["clasificacion"],
            "estado": f["estado"],
        } for f in filas],
    })


def _ruta_permitida(ruta):
    """True si `ruta` es un audio que este servidor tiene permiso de servir.

    Tres comprobaciones, y las tres importan:

      1. realpath() antes de comparar, para que un "..\\..\\" o un enlace
         simbolico no puedan escaparse de la carpeta de audios.
      2. La ruta real tiene que estar DENTRO de alguna raiz configurada. Se
         compara con el separador al final para que "C:\\AudiosOtros" no cuele
         como si estuviera dentro de "C:\\Audios".
      3. Extension de audio conocida. Aunque la BD solo guarda .wav, esto
         impide servir cualquier otra cosa si algun dia entrara una fila rara.
    """
    real = os.path.realpath(ruta)
    if not real.lower().endswith(AUDIO_EXTENSIONS):
        return False
    for _hid, raiz in AUDIO_ROOTS:
        base = os.path.realpath(raiz)
        if os.path.commonpath([real, base]) == base:
            return True
    return False


@app.route("/api/audio")
def api_audio():
    """Sirve el wav de una deteccion, para poder oirlo desde el dashboard.

    El parametro es el ID DE LA FILA, nunca una ruta: el navegador no puede
    nombrar un archivo del servidor, solo una fila que el propio sistema
    escribio. Es lo que convierte esto en algo seguro en vez de en un lector
    universal de ficheros.

    conditional=True habilita las peticiones por rango, que es lo que permite
    mover la cabecera del reproductor sin descargar el clip entero."""
    try:
        fila_id = int(request.args.get("id", ""))
    except ValueError:
        return jsonify({"error": "id invalido"}), 400

    try:
        ruta = db.ruta_por_id(fila_id)
    except Exception as e:
        return jsonify({"error": str(e)}), 503

    if not ruta:
        return jsonify({"error": "esa deteccion no existe"}), 404
    if not _ruta_permitida(ruta):
        # Puede pasar legitimamente si se cambio AUDIO_ROOT despues de haber
        # registrado filas con la ruta antigua.
        return jsonify({"error": "el archivo esta fuera de las carpetas permitidas"}), 403
    if not os.path.isfile(ruta):
        return jsonify({"error": "el archivo ya no esta en el disco"}), 404

    return send_file(ruta, mimetype="audio/wav", conditional=True)


@app.route("/api/fechas")
def api_fechas():
    """Dias con detecciones, para el selector de fecha."""
    try:
        filas = db.fechas_disponibles()
    except Exception as e:
        return jsonify({"error": str(e)}), 503
    return jsonify([{"dia": f["dia"].isoformat(), "n": f["n"]} for f in filas])


def _comprobar_puerto_libre():
    """Falla con un mensaje util si el puerto ya esta ocupado.

    Sin esto, Flask suelta un OSError de socket ("Only one usage of each socket
    address...") que no dice ni que puerto es ni como cambiarlo. Se comprueba
    antes de arrancar para no dejar a medias la conexion a MySQL."""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", DASHBOARD_PORT))
        except OSError:
            raise SystemExit(
                f"El puerto {DASHBOARD_PORT} ya esta ocupado por otro programa.\n"
                f"Elige otro en Monitor/.env:\n"
                f"    DASHBOARD_PORT=8060\n"
                f"Para ver quien lo tiene: netstat -ano | findstr :{DASHBOARD_PORT}")


def main():
    try:
        n = db.verificar_conexion()
        print(f"Conectado a MySQL. {n} deteccion(es) registradas.")
    except Exception as e:
        raise SystemExit(f"No se pudo conectar a MySQL: {e}\n"
                         f"Revisa Monitor/.env y que hayas corrido schema.sql")

    _comprobar_puerto_libre()
    print(f"Dashboard en http://localhost:{DASHBOARD_PORT}")
    app.run(host=DASHBOARD_HOST, port=DASHBOARD_PORT, debug=False)


if __name__ == "__main__":
    main()
