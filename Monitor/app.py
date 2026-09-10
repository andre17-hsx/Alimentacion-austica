"""
Dashboard web: una tabla de detecciones, con selector de hidrofono y paginacion.

Uso:
    python app.py

IMPORTANTE: este proceso NO importa TensorFlow. Solo lee de MySQL. El modelo
vive unicamente en watcher.py. Es a proposito: el servidor ya anda con la RAM
justa (ver la nota de BATCH_SIZE en ../Modelo/config.py) y no tiene sentido
tener una segunda copia del modelo cargada solo para pintar una tabla.

La unica excepcion parcial es /api/espectrograma, que importa numpy y scipy
(NO TensorFlow) bajo demanda para reproducir la entrada del modelo con
espectro_modelo.py. Si solo se sirve la tabla, esos modulos nunca se cargan.
"""
import os
from datetime import date, datetime, timedelta

from flask import Flask, jsonify, render_template, request, send_file

import comparaciones
import db
from monitor_config import (
    DASHBOARD_HOST, DASHBOARD_PORT, DASHBOARD_REFRESH_S, DASHBOARD_MAX_FILAS,
    DASHBOARD_POR_PAGINA, DASHBOARD_OPCIONES_PAGINA, HIDROFONOS,
    CLIP_DURACION_S, UMBRAL_EATING, AUDIO_ROOTS, AUDIO_EXTENSIONS,
    GRAFICO_MAX_CLIPS, COMPARACION_MAX_FILAS, SALUD_MAX_ATRASO_S,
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
        try:
            if os.path.commonpath([real, base]) == base:
                return True
        except ValueError:
            # En Windows, commonpath LANZA si las dos rutas estan en unidades
            # distintas ("Paths don't have the same drive"). Con una raiz en D:
            # y el clip en C:, esa excepcion subia sin capturar hasta
            # /api/audio y el usuario recibia un 500 opaco en vez del 403 que
            # toca. Rutas en otra unidad simplemente no estan dentro de esta
            # raiz: se sigue con la siguiente.
            continue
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
    ruta, error = _ruta_del_clip()
    if error:
        return error
    return send_file(ruta, mimetype="audio/wav", conditional=True)


def _ruta_del_clip():
    """Resuelve ?id= a la ruta del wav, aplicando TODAS las barreras.

    Devuelve (ruta, None) o (None, respuesta_de_error). Compartido por
    /api/audio y /api/espectrograma para que los dos endpoints que abren un
    archivo del disco pasen por exactamente el mismo filtro: si un dia se
    relaja uno y no el otro, el mas laxo es el agujero."""
    try:
        fila_id = int(request.args.get("id", ""))
    except ValueError:
        return None, (jsonify({"error": "id invalido"}), 400)

    try:
        ruta = db.ruta_por_id(fila_id)
    except Exception as e:
        return None, (jsonify({"error": str(e)}), 503)

    if not ruta:
        return None, (jsonify({"error": "esa deteccion no existe"}), 404)
    if not _ruta_permitida(ruta):
        # Puede pasar legitimamente si se cambio AUDIO_ROOT despues de haber
        # registrado filas con la ruta antigua.
        return None, (jsonify({"error": "el archivo esta fuera de las carpetas permitidas"}), 403)
    if not os.path.isfile(ruta):
        return None, (jsonify({"error": "el archivo ya no esta en el disco"}), 404)
    return ruta, None


@app.route("/api/espectrograma")
def api_espectrograma():
    """La entrada del modelo para una deteccion, como PNG en escala de grises.

    Es el log-mel de 128 bandas que recibe la red, calculado con
    espectro_modelo.py (numpy, sin TensorFlow -- ver alli por que). El color lo
    pone el navegador con la misma paleta del otro espectrograma.

    La escala va en cabeceras X-Espectro-*, no dentro de la imagen: el
    frontend las necesita para pintar el eje y para mostrar el rango, y un PNG
    no tiene donde llevarlas de forma comoda. ?min= y ?max= fijan la escala,
    que es lo que permite comparar dos clips con los mismos colores.

    Se deja cachear al navegador un dia: un clip no cambia, y volver a un clip
    ya visto no deberia costarle nada al servidor."""
    ruta, error = _ruta_del_clip()
    if error:
        return error

    vmin = _flotante("min")
    vmax = _flotante("max")
    if vmin is not None and vmax is not None and vmax <= vmin:
        return jsonify({"error": "max debe ser mayor que min"}), 400

    import espectro_modelo   # importa numpy/scipy solo si alguien pide esta vista
    try:
        png, meta = espectro_modelo.imagen(ruta, vmin, vmax)
    except RuntimeError as e:
        # load_wav: wav corrupto, truncado o ilegible. 422 y no 500: el
        # archivo existe, es su contenido lo que no sirve.
        return jsonify({"error": f"audio ilegible: {e}"}), 422

    resp = app.response_class(png, mimetype="image/png")
    resp.headers["Cache-Control"] = "private, max-age=86400"
    for clave, valor in meta.items():
        resp.headers["X-Espectro-" + clave.replace("_", "-").title()] = str(valor)
    # Sin esto, fetch() no deja leer las cabeceras X-* aunque sea mismo origen
    # a traves de algunos proxies.
    resp.headers["Access-Control-Expose-Headers"] = ", ".join(
        "X-Espectro-" + k.replace("_", "-").title() for k in meta)
    return resp


def _flotante(nombre):
    """?nombre= como float, o None si falta o no es un numero. Los NaN e
    infinitos tambien cuentan como 'no es un numero': llegarian a la
    normalizacion y dejarian la imagen entera en un solo color."""
    texto = request.args.get(nombre, "")
    try:
        v = float(texto)
    except ValueError:
        return None
    return v if v == v and abs(v) != float("inf") else None


def _diagnostico(filas, ahora, max_atraso_s):
    """(estado_global, [detalle por hidrofono]) a partir de lo que hay en la BD.

    Separado del endpoint para poder testearlo sin MySQL ni reloj real: la
    logica interesante es esta, no el jsonify.

    Un hidrofono SIN NINGUNA fila en la ventana consultada tambien es un fallo
    ("sin_datos"), no un hueco que se pueda ignorar. Si solo se mirara el
    atraso de los que si aparecen, un equipo apagado hace tres dias no saldria
    en el informe -- desapareceria de el, que es lo contrario de avisar."""
    por_hid = {f["hidrofono"]: f for f in filas}
    detalle, sanos = [], True

    for hid in HIDROFONOS:
        f = por_hid.get(hid)
        if not f or not f["ultima_grabacion"]:
            detalle.append({"hidrofono": hid, "estado": "sin_datos",
                            "ultima_grabacion": None, "atraso_s": None,
                            "clips": 0, "errores": 0})
            sanos = False
            continue

        atraso = int((ahora - f["ultima_grabacion"]).total_seconds())
        ok = atraso <= max_atraso_s
        sanos = sanos and ok
        detalle.append({
            "hidrofono": hid,
            "estado": "ok" if ok else "atrasado",
            "ultima_grabacion": f["ultima_grabacion"].isoformat(),
            "ultimo_procesado": f["ultimo_procesado"].isoformat() if f["ultimo_procesado"] else None,
            # Negativo si el reloj del servidor va por detras de la hora del
            # nombre del archivo. Se deja tal cual en vez de recortarlo a 0:
            # un desfase de relojes es un problema real que conviene ver.
            "atraso_s": atraso,
            "clips": int(f["n"]),
            "errores": int(f["n_error"] or 0),
        })

    return ("ok" if sanos else "atrasado"), detalle


@app.route("/api/salud")
def api_salud():
    """Estado del sistema, para poder vigilarlo desde fuera.

    Existe porque hasta ahora la unica forma de saber que el watcher se habia
    caido era abrir el dashboard y notar un hueco en la linea de tiempo -- que
    es indistinguible de "no hubo grabaciones". Esto da algo concreto a lo que
    apuntar un monitor o una tarea programada.

    El CODIGO HTTP es la respuesta corta, para que sirva a un monitor tonto que
    solo mira si hay 200:

        200  todos los hidrofonos con detecciones recientes
        503  alguno atrasado o sin datos, o MySQL no responde

    El cuerpo trae el detalle por hidrofono para el diagnostico. NO carga
    TensorFlow ni comprueba el watcher directamente: se infiere de que esten
    entrando filas, que es lo que de verdad importa -- un watcher vivo que no
    escribe nada es igual de inutil que uno muerto."""
    ahora = datetime.now()
    # Ventana de consulta generosa frente al umbral, para poder informar del
    # atraso real de un hidrofono que lleva horas mudo en vez de solo decir
    # "sin datos".
    ventana = max(timedelta(days=1), timedelta(seconds=SALUD_MAX_ATRASO_S * 10))

    try:
        filas = db.estado_por_hidrofono(ahora - ventana)
    except Exception as e:
        return jsonify({"estado": "sin_bd", "error": str(e),
                        "hidrofonos": []}), 503

    estado, detalle = _diagnostico(filas, ahora, SALUD_MAX_ATRASO_S)
    cuerpo = {
        "estado": estado,
        "ahora": ahora.isoformat(),
        "max_atraso_s": SALUD_MAX_ATRASO_S,
        "ventana_consultada_h": round(ventana.total_seconds() / 3600, 1),
        "hidrofonos": detalle,
    }
    return jsonify(cuerpo), (200 if estado == "ok" else 503)


@app.route("/api/fechas")
def api_fechas():
    """Dias con detecciones, para el selector de fecha."""
    try:
        filas = db.fechas_disponibles()
    except Exception as e:
        return jsonify({"error": str(e)}), 503
    return jsonify([{"dia": f["dia"].isoformat(), "n": f["n"]} for f in filas])


@app.route("/comparacion")
def comparacion():
    """Pantalla para poner dos modelos lado a lado.

    Vive aparte del dashboard a proposito: el dashboard muestra lo que el
    sistema esta decidiendo AHORA (una sola clasificacion, la de produccion), y
    mezclar ahi las salidas de un modelo candidato haria dudar de que se esta
    mirando. Esta pantalla no lee `detecciones`, lee el CSV que escribe
    comparar_modelos.py."""
    return render_template(
        "comparacion.html",
        hidrofonos=HIDROFONOS,
        hidrofono_activo=_hidrofono_pedido(),
        por_pagina=DASHBOARD_POR_PAGINA,
        opciones_pagina=DASHBOARD_OPCIONES_PAGINA,
        # Para estimar el fin de un clip cuyo nombre no trae la hora de corte.
        duracion_clip_s=CLIP_DURACION_S,
    )


@app.route("/api/comparacion/opciones")
def api_comparacion_opciones():
    """Que modelos y que dias hay en el CSV, para poblar los selectores.

    Se lee el CSV entero para responder esto. Es asumible: son decenas de miles
    de filas como mucho, y la alternativa (un indice aparte) puede quedar
    desincronizada con el archivo, que es justo lo que no queremos en una
    herramienta que se usa para decidir si un modelo entra a produccion."""
    try:
        filas = comparaciones.leer()
    except Exception as e:
        return jsonify({"error": str(e)}), 503
    return jsonify({
        "modelos": comparaciones.modelos(filas),
        "dias": [d.isoformat() for d in comparaciones.dias(filas)],
    })


def _pivotar(filas, modelo_a, modelo_b):
    """[filas largas] -> [{clip, a, b}] con solo los clips que TIENEN los dos.

    Un clip evaluado por un modelo y no por el otro se descarta en vez de
    pintarse con un hueco: no es una discrepancia, es una tanda incompleta, y
    contarlo como diferencia seria mentir. El endpoint informa cuantos se
    cayeron por eso para que se vea que falta correr el otro modelo."""
    por_clip = {}
    for f in filas:
        if f["modelo"] not in (modelo_a, modelo_b):
            continue
        clip = por_clip.setdefault(f["ruta"], {})
        clip[f["modelo"]] = f

    completos, incompletos = [], 0
    for clip in por_clip.values():
        a, b = clip.get(modelo_a), clip.get(modelo_b)
        if a is None or b is None:
            incompletos += 1
            continue
        completos.append((a, b))

    completos.sort(key=lambda par: par[0]["hora_grabacion"])
    return completos, incompletos


@app.route("/api/comparacion")
def api_comparacion():
    """Los clips de un dia con lo que dijo cada uno de los dos modelos.

    `solo=discrepancias` deja unicamente los clips donde las etiquetas no
    coinciden, que es el modo en el que esta pantalla se usa de verdad: en un
    dia normal la inmensa mayoria de los clips son repose y los dos modelos
    coinciden, asi que pasarlos todos por pantalla esconde las diferencias."""
    modelo_a = (request.args.get("modelo_a") or "").strip()
    modelo_b = (request.args.get("modelo_b") or "").strip()
    if not modelo_a or not modelo_b:
        return jsonify({"error": "hacen falta modelo_a y modelo_b"}), 400
    if modelo_a == modelo_b:
        return jsonify({"error": "modelo_a y modelo_b son el mismo"}), 400

    hidrofono = _hidrofono_pedido()
    dia, desde, hasta = _rango_del_dia(request.args.get("dia"))
    solo_discrepancias = request.args.get("solo") == "discrepancias"
    por_pagina = _entero("por_pagina", DASHBOARD_POR_PAGINA, 1, COMPARACION_MAX_FILAS)
    pagina = _entero("pagina", 1, 1, 10_000_000)

    try:
        filas = comparaciones.leer()
    except Exception as e:
        return jsonify({"error": str(e)}), 503

    filas = [f for f in filas
             if f["hidrofono"] == hidrofono and desde <= f["hora_grabacion"] < hasta]
    pares, incompletos = _pivotar(filas, modelo_a, modelo_b)

    # Los conteos se calculan SIEMPRE sobre el dia entero, nunca sobre la pagina
    # visible: "12 discrepancias" tiene que significar 12 en el dia, no 12 entre
    # las 50 filas que ahora mismo se ven.
    n_total = len(pares)
    n_distintos = sum(1 for a, b in pares if a["clasificacion"] != b["clasificacion"])

    if solo_discrepancias:
        pares = [p for p in pares if p[0]["clasificacion"] != p[1]["clasificacion"]]

    total = len(pares)
    total_paginas = max(1, -(-total // por_pagina))
    pagina = min(pagina, total_paginas)
    visibles = pares[(pagina - 1) * por_pagina: pagina * por_pagina]

    return jsonify({
        "dia": dia.isoformat(),
        "hidrofono": hidrofono,
        "modelo_a": modelo_a,
        "modelo_b": modelo_b,
        "n_clips": n_total,
        "n_discrepancias": n_distintos,
        "n_incompletos": incompletos,
        "total": total,
        "pagina": pagina,
        "por_pagina": por_pagina,
        "total_paginas": total_paginas,
        "desde_fila": (pagina - 1) * por_pagina + 1 if total else 0,
        "hasta_fila": min(pagina * por_pagina, total),
        "filas": [{
            # El id es el de `detecciones`: es lo unico que /api/audio acepta.
            "id": a["deteccion_id"],
            "archivo": a["archivo"],
            "hora": a["hora_grabacion"].strftime("%H:%M:%S"),
            "distinto": a["clasificacion"] != b["clasificacion"],
            "a": {"clasificacion": a["clasificacion"],
                  "conf_eating": round(a["conf_eating"] * 100, 1),
                  "conf_aireacion": round(a["conf_aireacion"] * 100, 1)},
            "b": {"clasificacion": b["clasificacion"],
                  "conf_eating": round(b["conf_eating"] * 100, 1),
                  "conf_aireacion": round(b["conf_aireacion"] * 100, 1)},
        } for a, b in visibles],
    })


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
