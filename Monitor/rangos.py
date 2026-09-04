"""Rangos de fechas para los scripts de linea de comandos.

Existia duplicado en backfill.py y comparar_modelos.py: dos copias casi
identicas de la misma funcion, que ya habian divergido (comparar_modelos tenia
--dia y backfill no, sin ninguna razon de diseno detras). Vive aqui para que
los dos scripts entiendan exactamente lo mismo por "del 1 al 7 de agosto".

La regla que hay que preservar por encima de todo: **--desde y --hasta son dias
COMPLETOS e INCLUSIVOS**. `--hasta 2026-08-07` cubre hasta las 23:59:59 de ese
dia. Se devuelve como limite EXCLUSIVO (medianoche del 8) porque asi es como se
compara luego (`desde <= hora < hasta`) y como filtra db._filtros. Si esto se
rompiera, un backfill de una semana procesaria hasta el dia 6 y el ultimo dia
quedaria fuera en silencio: nadie mira un rango de siete dias y cuenta los
clips que salieron.
"""
from datetime import datetime, timedelta

FORMATO = "%Y-%m-%d"


def dia(texto, nombre):
    """'YYYY-MM-DD' -> datetime a medianoche. SystemExit si no encaja.

    SystemExit y no ValueError: esto lo llaman scripts de consola, y lo util
    ahi es un mensaje que diga que formato se esperaba, no un traceback."""
    try:
        return datetime.strptime(texto, FORMATO)
    except ValueError:
        raise SystemExit(
            f"--{nombre} debe tener el formato YYYY-MM-DD (recibido: {texto!r})")


def resolver(desde=None, hasta=None, un_dia=None, dias=None):
    """Devuelve (desde, hasta, descripcion) con `hasta` EXCLUSIVO.

    Precedencia, de mas especifico a menos:

      un_dia            atajo para ese dia completo
      desde y/o hasta   rango explicito; el que falte queda abierto
      dias              las ultimas N*24 horas contadas desde AHORA
      nada              todo el historico

    `dias` cuenta horas hacia atras, no dias naturales: a las 15:00, dias=1
    empieza ayer a las 15:00. Es el comportamiento que ya tenia backfill y se
    conserva, pero la descripcion lo dice para que nadie se sorprenda.
    """
    if un_dia:
        inicio = dia(un_dia, "dia")
        return inicio, inicio + timedelta(days=1), f"{inicio:%Y-%m-%d} (dia completo)"

    if desde or hasta:
        ini = dia(desde, "desde") if desde else datetime.min
        fin = (dia(hasta, "hasta") + timedelta(days=1)) if hasta else datetime.max
        if ini >= fin:
            raise SystemExit(f"El rango esta al reves: --desde {desde} no puede ser "
                             f"posterior a --hasta {hasta}")
        izq = f"{ini:%Y-%m-%d} 00:00:00" if desde else "desde el principio"
        der = f"{fin - timedelta(seconds=1):%Y-%m-%d %H:%M:%S}" if hasta else "sin limite"
        return ini, fin, f"{izq}  ->  {der}"

    if dias:
        ini = datetime.now() - timedelta(days=dias)
        return ini, datetime.max, (f"{ini:%Y-%m-%d %H:%M:%S}  ->  ahora "
                                   f"(ultimas {dias * 24} horas)")

    return datetime.min, datetime.max, "todo el historico"


def agregar_argumentos(ap, con_dias=None):
    """Registra --dia/--desde/--hasta (y --dias) en un ArgumentParser.

    Se centraliza tambien el texto de la ayuda: que los dos scripts describan
    el mismo argumento con palabras distintas es como empezo la divergencia."""
    ap.add_argument("--dia", help="un solo dia completo, YYYY-MM-DD")
    ap.add_argument("--desde", help="primer dia, YYYY-MM-DD (incluido)")
    ap.add_argument("--hasta", help="ultimo dia, YYYY-MM-DD (incluido)")
    if con_dias is not None:
        ap.add_argument("--dias", type=int, default=con_dias,
                        help="atajo: ultimas N*24 horas. Se ignora si usas "
                             "--dia o --desde/--hasta")
    return ap


def desde_args(args):
    """Atajo para el caso normal: resolver() leyendo el Namespace de argparse."""
    return resolver(desde=args.desde, hasta=args.hasta, un_dia=args.dia,
                    dias=getattr(args, "dias", None))
