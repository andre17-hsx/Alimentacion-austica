"""
Metricas que miran la SECUENCIA de clips y la CALIDAD del porcentaje, no solo
el acierto por clip. Se agregaron porque evaluate.py mide todo clip a clip con
umbral 0.5, y eso no distingue los dos problemas que le llegan a la maquina de
estados aguas abajo:

  - un pico aislado (un clip alto rodeado de bajos) y un bloque de 40 falsos
    positivos contiguos pesan igual en la tasa de FP, pero para el lazo son
    cosas muy distintas;
  - un eating real que parpadea entre 0.4 y 0.6 cuenta como ~50% de acierto sin
    decir que la senal es inestable.

Tres familias de metricas, todas sobre las probabilidades YA calculadas (no
vuelve a correr el modelo):

  1. Picos y valles aislados. Dentro de cada secuencia continua (misma sesion,
     mismo hidrofono, clips consecutivos en el tiempo), un PICO es un clip
     >= umbral cuyos dos vecinos estan por debajo; un VALLE es lo inverso. Se
     reportan por grupo de clase real: picos en repose* son disparos espurios,
     valles en eating* son huecos en una tanda real.
  2. Flicker: cruces del umbral por minuto dentro de cada secuencia. Mide la
     inestabilidad de la senal independientemente de si acierta.
  3. Calibracion de la cabeza eating: tabla de fiabilidad por decil (prob.
     media predicha vs fraccion real de eating), ECE y AUC. Dice si "80%"
     significa 80%.

Limite conocido: la calibracion usa la etiqueta binaria. Las sesiones con
forrajeo (junio) son eating de BAJA intensidad segun el criterio del usuario y
deberian salir con porcentaje bajo; contra la etiqueta binaria eso se ve como
"subconfianza". Mientras no haya etiqueta graduada, leer la tabla con eso en
mente.

La secuencia se corta cuando entre un clip y el siguiente pasan mas de
MAX_GAP_S segundos (o falta la hora en el nombre): ahi no hay "vecino" real.
"""
import os
import sys
import re
from datetime import datetime
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import numpy as np

from config import CLIP_DURATION_S

# Mismo formato que trace_feeding_session.TS_RE (no se importa para no
# arrastrar feeding_intensity y sus dependencias a la evaluacion).
TS_RE = re.compile(r"(\d{2})_(\d{2})_(\d{4})\s+(\d{2})_(\d{2})_(\d{2})")

# Un clip dura CLIP_DURATION_S; si el siguiente empieza mas tarde que esto,
# hubo un hueco (archivo descartado por corrupto, pausa de grabacion) y no
# se consideran vecinos.
MAX_GAP_S = CLIP_DURATION_S * 1.5

GRUPO_EATING = ("eating", "eating_aireation")
GRUPO_REPOSE = ("repose", "repose_aireation")


def timestamp_from_path(path):
    m = TS_RE.search(os.path.basename(path))
    if not m:
        return None
    d, mo, y, hh, mm, ss = (int(g) for g in m.groups())
    try:
        return datetime(y, mo, d, hh, mm, ss)
    except ValueError:
        return None


def build_sequences(rows):
    """Agrupa indices de `rows` en secuencias temporalmente continuas.

    Devuelve lista de listas de indices (sobre `rows`), cada una ordenada por
    hora, y el numero de clips sin hora (excluidos)."""
    por_grupo = defaultdict(list)
    sin_ts = 0
    for i, r in enumerate(rows):
        ts = timestamp_from_path(r["file"])
        if ts is None:
            sin_ts += 1
            continue
        por_grupo[(r.get("session"), r.get("hydrophone"))].append((ts, i))

    secuencias = []
    for clave in sorted(por_grupo, key=str):
        items = sorted(por_grupo[clave])
        actual = [items[0][1]]
        for (t_prev, _), (t, i) in zip(items, items[1:]):
            if (t - t_prev).total_seconds() > MAX_GAP_S:
                secuencias.append(actual)
                actual = []
            actual.append(i)
        secuencias.append(actual)
    return secuencias, sin_ts


def picos_y_valles(probs, labels, secuencias, umbral):
    """Cuenta picos y valles aislados por grupo de clase real.

    Solo se evaluan clips con vecino a ambos lados Y cuyos vecinos tienen la
    misma etiqueta real (asi un pico en el borde entre una tanda de eating y
    el reposo posterior no cuenta como espurio)."""
    res = {"eating": {"picos": 0, "valles": 0, "altos": 0, "bajos": 0, "n": 0},
           "repose": {"picos": 0, "valles": 0, "altos": 0, "bajos": 0, "n": 0}}
    alto = probs >= umbral
    for seq in secuencias:
        for a, b, c in zip(seq, seq[1:], seq[2:]):
            if not (labels[a] == labels[b] == labels[c]):
                continue
            g = "eating" if labels[b] in GRUPO_EATING else "repose"
            r = res[g]
            r["n"] += 1
            if alto[b]:
                r["altos"] += 1
                if not alto[a] and not alto[c]:
                    r["picos"] += 1
            else:
                r["bajos"] += 1
                if alto[a] and alto[c]:
                    r["valles"] += 1
    return res


def flicker(probs, labels, secuencias, umbral):
    """Cruces del umbral por minuto, por grupo de clase real. Solo se cuentan
    cruces entre dos clips con la misma etiqueta real."""
    alto = probs >= umbral
    cruces = {"eating": 0, "repose": 0}
    minutos = {"eating": 0.0, "repose": 0.0}
    for seq in secuencias:
        for a, b in zip(seq, seq[1:]):
            if labels[a] != labels[b]:
                continue
            g = "eating" if labels[b] in GRUPO_EATING else "repose"
            minutos[g] += CLIP_DURATION_S / 60.0
            if alto[a] != alto[b]:
                cruces[g] += 1
    return {g: (cruces[g], minutos[g]) for g in cruces}


def auc(y_true, scores):
    """AUC por rangos (Mann-Whitney), sin sklearn. None si falta una clase."""
    y_true = np.asarray(y_true).astype(bool)
    scores = np.asarray(scores, dtype=float)
    n_pos, n_neg = y_true.sum(), (~y_true).sum()
    if n_pos == 0 or n_neg == 0:
        return None
    orden = np.argsort(scores)
    rangos = np.empty(len(scores), dtype=float)
    # rangos promedio para empates
    s = scores[orden]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        rangos[orden[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return (rangos[y_true].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def calibracion(probs, y_true, n_bins=10):
    """Tabla de fiabilidad y ECE (error de calibracion esperado)."""
    probs = np.asarray(probs, dtype=float)
    y_true = np.asarray(y_true, dtype=float)
    bordes = np.linspace(0.0, 1.0, n_bins + 1)
    filas = []
    ece = 0.0
    n = len(probs)
    for lo, hi in zip(bordes, bordes[1:]):
        m = (probs >= lo) & (probs < hi) if hi < 1.0 else (probs >= lo) & (probs <= hi)
        k = int(m.sum())
        if k == 0:
            filas.append((lo, hi, 0, None, None))
            continue
        pred = float(probs[m].mean())
        real = float(y_true[m].mean())
        ece += (k / n) * abs(pred - real)
        filas.append((lo, hi, k, pred, real))
    return filas, ece


def reportar(probs, labels, rows, umbral=0.5):
    """Imprime las tres familias de metricas para la cabeza eating."""
    probs = np.asarray(probs, dtype=float).reshape(-1)
    labels = list(labels)
    y_true = np.array([l in GRUPO_EATING for l in labels], dtype=int)

    secuencias, sin_ts = build_sequences(rows)
    n_seq = len(secuencias)
    n_en_seq = sum(len(s) for s in secuencias)
    print(f"\n--- Metricas temporales de 'eating' (umbral {umbral}) ---")
    print(f"  {n_seq} secuencias continuas, {n_en_seq} clips; "
          f"{sin_ts} sin hora en el nombre (excluidos); huecos > {MAX_GAP_S:.0f}s cortan la secuencia")

    pv = picos_y_valles(probs, labels, secuencias, umbral)
    r = pv["repose"]
    if r["altos"]:
        print(f"  Picos aislados en repose*:  {r['picos']}/{r['altos']} de los clips altos "
              f"({100*r['picos']/r['altos']:.1f}%)  [{r['altos']} altos sobre {r['n']} clips con vecinos]")
    else:
        print(f"  Picos aislados en repose*:  0 clips altos sobre {r['n']} con vecinos")
    e = pv["eating"]
    if e["bajos"]:
        print(f"  Valles aislados en eating*: {e['valles']}/{e['bajos']} de los clips bajos "
              f"({100*e['valles']/e['bajos']:.1f}%)  [{e['bajos']} bajos sobre {e['n']} clips con vecinos]")
    else:
        print(f"  Valles aislados en eating*: 0 clips bajos sobre {e['n']} con vecinos")
    print("    (pico = alto con ambos vecinos bajos; valle = bajo con ambos vecinos altos; "
          "solo se cuentan tripletes con la misma etiqueta real)")

    fl = flicker(probs, labels, secuencias, umbral)
    for g, nombre in (("repose", "repose*"), ("eating", "eating*")):
        c, mins = fl[g]
        if mins > 0:
            print(f"  Flicker en {nombre:8s}: {c} cruces en {mins:.0f} min  = {c/mins:.2f} cruces/min")

    print(f"\n--- Calidad del porcentaje de 'eating' ---")
    a = auc(y_true, probs)
    print(f"  AUC: {a:.3f}" if a is not None else "  AUC: n/a (falta una clase)")
    filas, ece = calibracion(probs, y_true)
    print(f"  ECE: {ece:.3f}  (0 = perfectamente calibrado)")
    print(f"  {'rango':>12s} {'n':>6s} {'pred.media':>11s} {'real':>7s} {'diff':>7s}")
    for lo, hi, k, pred, real in filas:
        if k == 0:
            print(f"  {lo:5.1f}-{hi:4.1f}   {0:6d}       --      --      --")
        else:
            print(f"  {lo:5.1f}-{hi:4.1f}   {k:6d}   {pred:9.3f}   {real:5.3f}  {real-pred:+6.3f}")
    print("    (real = fraccion de clips etiquetados eating en ese rango; las sesiones de forrajeo "
          "son eating de baja intensidad y deberian caer en los rangos bajos)")
