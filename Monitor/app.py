"""
Dashboard web: una tabla de detecciones, con selector de hidrofono y paginacion.

Uso:
    python app.py

IMPORTANTE: este proceso NO importa TensorFlow. Solo lee de MySQL. El modelo
vive unicamente en watcher.py. Es a proposito: el servidor ya anda con la RAM
justa (ver la nota de BATCH_SIZE en ../Modelo/config.py) y no tiene sentido
tener una segunda copia del modelo cargada solo para pintar una tabla.
"""
from datetime import date, datetime, timedelta

from flask import Flask, jsonify, render_template, request

import db
from monitor_config import (
    DASHBOARD_HOST, DASHBOARD_PORT, DASHBOARD_REFRESH_S, DASHBOARD_MAX_FILAS,
    DASHBOARD_POR_PAGINA, DASHBOARD_OPCIONES_PAGINA, HIDROFONOS,
    CLIP_DURACION_S, UMBRAL_EATING,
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

    return jsonify({
        "hidrofono": hidrofono,
        "dia": dia.isoformat(),
        "duracion_clip_s": CLIP_DURACION_S,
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


@app.route("/api/fechas")
def api_fechas():
    """Dias con detecciones, para el selector de fecha."""
    try:
        filas = db.fechas_disponibles()
    except Exception as e:
        return jsonify({"error": str(e)}), 503
    return jsonify([{"dia": f["dia"].isoformat(), "n": f["n"]} for f in filas])


def main():
    try:
        n = db.verificar_conexion()
        print(f"Conectado a MySQL. {n} deteccion(es) registradas.")
    except Exception as e:
        raise SystemExit(f"No se pudo conectar a MySQL: {e}\n"
                         f"Revisa Monitor/.env y que hayas corrido schema.sql")

    print(f"Dashboard en http://localhost:{DASHBOARD_PORT}")
    app.run(host=DASHBOARD_HOST, port=DASHBOARD_PORT, debug=False)


if __name__ == "__main__":
    main()
