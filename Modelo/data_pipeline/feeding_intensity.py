"""
Indice de intensidad de alimentacion: mide CUANTA actividad de masticacion hay
en un clip, en vez de responder SI/NO como el clasificador.

Por que existe este modulo (importante): la cabeza "eating" del modelo emite
P(clase = eating), no intensidad. Se entreno con binary_crossentropy sobre
etiquetas duras 0/1 -- todo clip en la carpeta eating, fuerte o debilisimo, tuvo
target exactamente 1.0 -- asi que aprendio a saturar en los extremos y nunca
recibio señal de que un eating debil deba dar un numero menor. El lazo de control
de alimentacion, en cambio, es un detector de CAIDAS de intensidad ("si baja de
la intensidad cae lo suficiente, volver a lanzar"), y para eso necesita una
senal graduada. El umbral concreto y la histeresis los fija el operador sobre
la escala que produzca este modulo, no al reves.
Este indice provee esa señal, medida directamente sobre el audio y auditable a
mano, sin depender del modelo entrenado.

METRICA PRINCIPAL: ratio_db
  Energia en CLICK_BAND_HZ (5-12kHz) contra REFERENCE_BAND_HZ (1-3kHz), en dB.
  Elegida empiricamente con sweep_intensity_features.py (que metrica) y
  sweep_click_bands.py (que bandas), sobre ~300 clips por clase:

      metrica         AUC aireador OFF   AUC aireador ON
      ratio_db             0.869              0.985
      pct_active_10        0.555              0.985

  Es la unica candidata que funciona en AMBOS regimenes, y ademas:
  - Es invariante a ganancia (es un cociente de dos bandas), asi que no la
    afecta que el hidrofono 44 grabe 5-10dB mas fuerte que el 38.
  - Tiene un punto de corte fisicamente interpretable cerca de 0 dB: negativo
    = domina la banda de fondo, positivo = domina la banda del click.
  - Ordena correctamente el caso que origino todo. Con la banda anterior
    (3-10k / 0.7-3k) los clips disputados de 21:xx daban -2.0 a -2.7 dB y los
    confirmados de 08:xx +2.7 a +4.1 dB: separados, pero ambos grupos caian del
    mismo lado del umbral optimo calibrado (-2.55) y 2 de los 3 disputados se
    clasificaban MAL. Con la banda actual (5-12k / 1-3k) la separacion pasa a
    ser por signo -- 21:xx en -6.20 a -4.79 y 08:xx en +0.56 a +2.01 -- lo que
    hace el umbral mucho mas robusto.

METRICA SECUNDARIA (solo compuerta binaria): pct_active
  Densidad de ventanas de 5ms con actividad sobre el piso de ruido del clip.

  NO USARLA COMO INTENSIDAD. Medido sobre dos tandas reales completas, NO es
  monotona: sube durante la primera mitad del descenso y recien despues baja
  (Spearman -0.475 contra -0.961 de ratio_db, y su pico cae a mitad de la tanda
  en vez de al inicio). La causa es que con masticacion muy densa los propios
  clicks elevan el piso de ruido (percentil 25), asi que menos ventanas superan
  piso+10dB; al ralear la actividad cada click destaca mas y la metrica sube.
  Consecuencia: el mismo valor aparece en momentos opuestos del ciclo, o sea
  que es ambigua.

  Se conserva unicamente como segunda condicion en INTENSITY_THRESHOLDS, donde
  solo importa si supera un umbral y no cuanto. Ahi si aporta: descarto los 3
  clips disputados de 21:xx que ratio_db sola dejaba pasar.
  Se calcula asi:
  1. Se aisla la banda de clicks (CLICK_BAND_HZ).
  2. Envolvente RMS en ventanas cortas (INTENSITY_WIN_S, 5ms).
  3. Piso de ruido = percentil bajo de esa envolvente (INTENSITY_FLOOR_PERCENTILE).
  4. pct_active = % de ventanas que superan piso + INTENSITY_ACTIVE_DB.

NO USAR rms_band_db como indice: en el barrido dio AUC 0.998 en regimen ON,
pero SEPARANDO AL REVES (eating_aireation ~9dB mas bajo que repose_aireation).
Eso no es actividad de masticacion: los clips reales de eating_aireation vienen
todos de una sola sesion (03/08, 09-12h, hidrofono 38) y esa metrica esta
separando la SESION, no el comportamiento. Es un confundidor, no una señal.

NOTA / trampa ya verificada -- no reemplazar el piso por mediana+k*MAD local:
ese enfoque SE SATURA en audio denso en clicks. Se implemento y se midio sobre
clips reales (en un denoise.py que ya se borro por no usarse): dio 2.29 clicks/s
en reposo contra 0.38 en eating real, o sea INVERTIDO, porque los propios clicks
elevan la mediana/MAD local y dejan de contarse como onsets. Por eso aqui el piso
es un percentil global del clip, no un umbral adaptativo local.

LIMITACION IMPORTANTE -- el indice NO es comparable entre regimenes de aireador:
sin aireador el piso de ruido es muy bajo, asi que fluctuaciones minimas superan
piso+10dB. Medido: Repose limpio (sin aireador) da ~3.5% de ventanas activas,
solapando con el rango de eating CON aireacion. Hay que calibrar y aplicar
umbrales SEPARADOS segun el aireador este ON u OFF (usa AireadorDetector de
aireador_detector.py, que no necesita TensorFlow).

Uso (desde la raiz del repo):
    python data_pipeline/feeding_intensity.py <archivo.wav> [<archivo2.wav> ...]
    python data_pipeline/feeding_intensity.py --self-test
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, para importar config/audio_io

import numpy as np
from scipy import signal

from config import (
    CLICK_BAND_HZ, REFERENCE_BAND_HZ, INTENSITY_WIN_S, INTENSITY_FLOOR_PERCENTILE,
    INTENSITY_ACTIVE_DB, INTENSITY_THRESHOLDS, INTENSITY_SCALE_ANCHORS, AIREADOR_BAND_HZ,
)
from audio_io import load_wav


def _bandpass(x, sr, band):
    """Filtro pasa-banda Butterworth de orden 4 (sosfilt por estabilidad numerica)."""
    lo, hi = band
    nyq = sr / 2.0
    hi = min(hi, nyq * 0.99)  # evita Wn>=1 si el sample rate fuera mas bajo de lo esperado
    if lo >= hi:
        raise ValueError(f"banda invalida para sr={sr}: {band}")
    sos = signal.butter(4, [lo, hi], btype="band", fs=sr, output="sos")
    return signal.sosfilt(sos, x)


def intensity_from_array(x, sr):
    """Calcula el indice sobre una forma de onda ya cargada.

    Devuelve un dict con:
      ratio_db    -- energia CLICK_BAND_HZ vs REFERENCE_BAND_HZ, en dB.
                     METRICA PRINCIPAL PARA MAGNITUD: es la unica monotona a lo
                     largo de una tanda, asi que es la que sirve como medida de
                     intensidad graduada (escala 0-100%). PERO es un COCIENTE
                     entre bandas: si algo ajeno a la masticacion contamina
                     REFERENCE_BAND_HZ (ej. un tono de equipo), el cociente se
                     hunde aunque los clicks reales esten intactos. Caso real:
                     44test_03_08_2026 15_22_10 (eating confirmado por el
                     usuario) dio ratio_db=-6.59 (parecia repose) por un tono
                     de ~1637Hz en la banda de referencia, mientras que
                     click_rate_hz (16.1/s) lo identifico correctamente como
                     eating fuerte -- identico al otro clip de referencia.
      pct_active  -- % de ventanas de 5ms con actividad de click sobre el piso.
                     Compuerta binaria: su MAGNITUD no es interpretable como
                     intensidad (ver nota sobre no-monotonicidad arriba).
      click_rate_hz -- eventos de click discretos por segundo, DENTRO de
                     CLICK_BAND_HZ (cuenta grupos de ventanas activas
                     consecutivas, no el % de tiempo activo). Mas robusto que
                     ratio_db para decidir SI/NO hay masticacion real, porque
                     nunca mira REFERENCE_BAND_HZ -- inmune a que algo ajeno
                     contamine esa banda (ver caso real arriba). NO es
                     monotono a lo largo de una tanda (sube mientras el
                     camaron agarra ritmo, luego baja -- Spearman -0.53/-0.41,
                     mismo patron que pct_active): sirve para decidir SI es
                     eating, no CUANTO. Validar y calibrar su umbral con
                     combine_intensity_metrics.py --m1 ratio_db --m2
                     click_rate_hz sobre el dataset completo antes de usarlo
                     como filtro de produccion -- lo medido aqui es sobre muy
                     pocos clips de referencia.
      click_regularity_cv -- coef. de variacion (std/media) del intervalo entre
                     clicks. Bajo = ritmo constante (masticacion real); alto =
                     esporadico. NaN si hay menos de 3 clicks. Exploratorio:
                     no calibrado todavia contra el dataset completo.
      prominence_db -- cuanto superan al piso las ventanas activas (mediana).
      floor_db    -- piso de ruido estimado, util para diagnostico.
      n_windows   -- cuantas ventanas se analizaron.
      aireador_db -- fraccion (dB) de la potencia del clip que cae en
                     AIREADOR_BAND_HZ (700-4000 Hz): 10*log10(P_banda /
                     P_total), del mismo Welch que ratio_db. Siempre <= 0. Es
                     la medida que separa ON/OFF (aireador_detector.py) y va
                     como auxiliar a la cabeza de aireador del modelo, que solo
                     con la CNN aprendio "fondo tranquilo = ON" al entrar
                     sesiones con aireador debil.
                     Fue ABSOLUTA (10*log10(P_banda)) hasta sept-2026 y se
                     hizo relativa porque, medida por sesion
                     (diagnose_aux_session_fingerprint.py), la dispersion
                     entre sesiones por ganancia del hidrofono (std 4.3 dB) era
                     igual al salto eating-repose dentro de una sesion, y en
                     regimen ON la clase explicaba el 0% de su varianza: el
                     modelo la usaba como huella de sesion, no como senal.
                     Dividir por la potencia total quita la ganancia.
    """
    x = np.asarray(x, dtype=np.float64)
    x = x - np.mean(x)

    win = max(1, int(INTENSITY_WIN_S * sr))
    n_windows = len(x) // win
    if n_windows < 2:
        # clip demasiado corto para medir densidad de actividad
        return dict(pct_active=0.0, prominence_db=0.0, ratio_db=float("-inf"),
                    floor_db=float("-inf"), n_windows=n_windows,
                    click_rate_hz=0.0, click_regularity_cv=float("nan"),
                    aireador_db=float("-inf"))

    env_db, floor_db, active = _ventanas_activas(x, sr, win, n_windows)
    pct_active = 100.0 * float(np.mean(active))
    prominence_db = float(np.median(env_db[active] - floor_db)) if np.any(active) else 0.0

    # click_rate_hz / click_regularity_cv: reusan el mismo `active` de arriba,
    # pero cuentan EVENTOS discretos (grupos de ventanas activas consecutivas)
    # en vez de fraccion de tiempo activo. Ver docstring de la funcion para el
    # caso real que motivo esto.
    inicios = _inicios_de_click(active)
    n_clicks = int(len(inicios))
    dur_s = len(x) / sr
    click_rate_hz = (n_clicks / dur_s) if dur_s > 0 else 0.0
    if n_clicks >= 3:
        t_inicios = inicios * INTENSITY_WIN_S
        intervalos = np.diff(t_inicios)
        media_interv = float(np.mean(intervalos))
        click_regularity_cv = float(np.std(intervalos) / media_interv) if media_interv > 0 else float("nan")
    else:
        click_regularity_cv = float("nan")

    # ratio de bandas sobre la señal completa (no filtrada)
    nperseg = min(4096, len(x))
    f, pxx = signal.welch(x, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    click_p = float(np.sum(pxx[(f >= CLICK_BAND_HZ[0]) & (f < CLICK_BAND_HZ[1])]))
    ref_p = float(np.sum(pxx[(f >= REFERENCE_BAND_HZ[0]) & (f < REFERENCE_BAND_HZ[1])]))
    ratio_db = 10 * np.log10((click_p + 1e-20) / (ref_p + 1e-20))
    aire_p = float(np.sum(pxx[(f >= AIREADOR_BAND_HZ[0]) & (f < AIREADOR_BAND_HZ[1])]))
    total_p = float(np.sum(pxx))
    aireador_db = 10 * np.log10((aire_p + 1e-20) / (total_p + 1e-20))

    return dict(pct_active=pct_active, prominence_db=prominence_db, ratio_db=ratio_db,
                floor_db=floor_db, n_windows=n_windows, click_rate_hz=click_rate_hz,
                click_regularity_cv=click_regularity_cv, aireador_db=aireador_db)


def _ventanas_activas(x, sr, win, n_windows):
    """Envolvente en la banda de clicks por ventanas de INTENSITY_WIN_S, su
    piso (percentil) y que ventanas lo superan por INTENSITY_ACTIVE_DB.
    Compartido por intensity_from_array y click_onsets_s."""
    xb = _bandpass(x, sr, CLICK_BAND_HZ)
    trimmed = xb[:n_windows * win].reshape(n_windows, win)
    env = np.sqrt(np.mean(trimmed ** 2, axis=1))
    env_db = 20 * np.log10(env + 1e-12)
    floor_db = float(np.percentile(env_db, INTENSITY_FLOOR_PERCENTILE))
    return env_db, floor_db, env_db > (floor_db + INTENSITY_ACTIVE_DB)


def _inicios_de_click(active):
    """Indices de ventana donde empieza cada grupo de ventanas activas."""
    inicios = np.where(np.diff(active.astype(int)) == 1)[0] + 1
    if active[0]:
        inicios = np.r_[0, inicios]
    return inicios


def click_onsets_s(x, sr):
    """Tiempos (s) de inicio de cada click del clip, con la misma deteccion
    que click_rate_hz. Para medir COMO se reparten los clicks en el clip
    (sueltos vs sostenidos), no solo cuantos hay."""
    x = np.asarray(x, dtype=np.float64)
    x = x - np.mean(x)
    win = max(1, int(INTENSITY_WIN_S * sr))
    n_windows = len(x) // win
    if n_windows < 2:
        return np.array([]), len(x) / sr
    _, _, active = _ventanas_activas(x, sr, win, n_windows)
    return _inicios_de_click(active) * INTENSITY_WIN_S, len(x) / sr


def feeding_intensity(path):
    """Igual que intensity_from_array pero cargando el WAV desde disco.
    Propaga RuntimeError si el archivo esta corrupto (usa try_load_wav del
    llamador si prefieres saltarlo en vez de fallar)."""
    x, sr = load_wav(path)
    return intensity_from_array(x, sr)


def intensidad_pct(metricas, aireador_on):
    """Intensidad de masticacion en escala 0-100%, para el lazo de control.

    Usa SOLO ratio_db: es la unica senal que resulto monotona a lo largo de una
    tanda real (Spearman -0.961 contra el tiempo, recorrido 11 dB). pct_active
    NO se usa aqui porque sube durante la primera mitad del descenso y baja
    despues -- el mismo valor aparece en momentos opuestos del ciclo, asi que
    como intensidad es ambigua.

    100% = ratio_db del eating pleno; 0% = ratio_db del reposo. Se satura fuera
    de ese rango, asi que un clip mas intenso que el ancla no da >100%.

    Lanza ValueError si el regimen pedido no tiene anclas calibradas, en vez de
    caer en unas anclas equivocadas sin avisar: un lazo de alimentacion operando
    con la escala mal anclada sobrealimenta."""
    anclas = INTENSITY_SCALE_ANCHORS.get(bool(aireador_on))
    if anclas is None:
        raise ValueError(
            f"No hay anclas de intensidad calibradas para aireador "
            f"{'ON' if aireador_on else 'OFF'}. Hace falta trazar una tanda completa "
            "en ese regimen con trace_feeding_session.py y anotar los ratio_db del "
            "primer clip (eating pleno) y del ultimo (reposo) en "
            "config.INTENSITY_SCALE_ANCHORS."
        )
    v100, v0 = anclas["ratio_db_100"], anclas["ratio_db_0"]
    if v100 <= v0:
        raise ValueError(f"Anclas invalidas: ratio_db_100 ({v100}) debe ser mayor que ratio_db_0 ({v0})")
    frac = (metricas["ratio_db"] - v0) / (v100 - v0)
    return 100.0 * min(1.0, max(0.0, frac))


def hay_eating(metricas, aireador_on):
    """Aplica los umbrales calibrados de INTENSITY_THRESHOLDS al dict que
    devuelve intensity_from_array/feeding_intensity.

    `aireador_on` (bool) selecciona el par de umbrales: el indice NO es
    comparable entre regimenes, asi que hay que decirle en cual esta. Ese dato
    sale de AireadorDetector (sin TensorFlow) o de la cabeza 'aireador' del
    modelo, ambos muy fiables (>99% de accuracy).

    Se exigen AMBAS condiciones. click_rate_hz (no pct_active) es la segunda
    metrica desde que validate_index_holdout.py --m2 click_rate_hz confirmo,
    con separacion train/test real, que generaliza mucho mejor: FP en TEST
    0.4%/0.0% (OFF/ON) contra 9.6%/0.2% con pct_active. Ver el historial
    completo en el comentario de INTENSITY_THRESHOLDS en config.py."""
    u = INTENSITY_THRESHOLDS[bool(aireador_on)]
    return (metricas["ratio_db"] >= u["ratio_db"]
            and metricas["click_rate_hz"] >= u["click_rate_hz"])


def _self_test():
    """Verifica el indice contra los clips de muestra locales, con los rangos
    medidos usando CLICK_BAND_HZ=(5000,12000) / REFERENCE_BAND_HZ=(1000,3000).

    El caso de referencia son los clips del 03/08 con aireacion: los de 21:xx
    que el usuario juzgo a oido como NO eating, y los de 08:xx que confirmo
    como eating real. Con esta banda ratio_db los separa por SIGNO, que es la
    propiedad que hace el umbral robusto (con la banda anterior, 3-10k, ambos
    grupos caian del mismo lado del corte optimo y 2 de los 3 clips de 21:xx se
    clasificaban mal).

    Si cambias las bandas en config.py, estos rangos hay que volver a medirlos.
    """
    import glob
    base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    casos = [
        ("21:xx (NO eating segun el usuario)",
         sorted(glob.glob(os.path.join(base, "Repose_aireation", "38test_03_08_2026 21_*.wav"))),
         (0.3, 1.5), (-8.0, -3.5)),
        ("08:xx (eating real confirmado)",
         sorted(glob.glob(os.path.join(base, "Eating aireation", "38test_03_08_2026 08_*.wav"))),
         (4.0, 9.5), (0.0, 3.0)),
    ]
    ok = True
    for nombre, paths, (p_lo, p_hi), (r_lo, r_hi) in casos:
        if not paths:
            print(f"[aviso] no encontre clips de muestra para '{nombre}', se omite")
            continue
        print(f"\n{nombre}")
        print(f"  esperado: pct_active en {p_lo}-{p_hi}%,  ratio_db en {r_lo} a {r_hi} dB")
        for p in paths:
            m = feeding_intensity(p)
            dentro = (p_lo <= m["pct_active"] <= p_hi) and (r_lo <= m["ratio_db"] <= r_hi)
            ok = ok and dentro
            print(f"  {'OK ' if dentro else 'MAL'} pct_active={m['pct_active']:5.2f}%  "
                  f"ratio={m['ratio_db']:6.2f}dB  piso={m['floor_db']:6.1f}dB  "
                  f"{os.path.basename(p)}")

    # Chequeo de aceptacion: los umbrales calibrados deben clasificar bien los 11
    # clips de referencia. Es el criterio que definimos con el usuario -- si un
    # cambio futuro de bandas o de umbrales lo rompe, este test lo detecta.
    print("\nClasificacion con los umbrales calibrados (regimen aireador ON):")
    u = INTENSITY_THRESHOLDS[True]
    print(f"  ratio_db >= {u['ratio_db']}  Y  click_rate_hz >= {u['click_rate_hz']}")
    for nombre, paths, _pr, _rr in casos:
        esperado = nombre.startswith("08:xx")
        for p in paths:
            m = feeding_intensity(p)
            pred = hay_eating(m, aireador_on=True)
            bien = (pred == esperado)
            ok = ok and bien
            print(f"  {'OK ' if bien else 'MAL'} {os.path.basename(p)[19:31]:14s} "
                  f"-> {'EATING' if pred else 'no eating':10s} (esperado "
                  f"{'EATING' if esperado else 'no eating'})")

    print("\nSelf-test:", "OK -- el indice reproduce la separacion medida y "
          "clasifica bien los 11 clips" if ok else "FALLO")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wavs", nargs="*", help="archivos .wav a medir")
    ap.add_argument("--self-test", action="store_true",
                     help="verifica contra los clips de muestra locales con valores esperados conocidos")
    args = ap.parse_args()

    if args.self_test:
        raise SystemExit(_self_test())

    if not args.wavs:
        ap.error("pasa al menos un .wav, o usa --self-test")

    print(f"{'pct_active':>11s} {'promin_dB':>10s} {'ratio_dB':>9s} {'piso_dB':>8s}  archivo")
    for p in args.wavs:
        m = feeding_intensity(p)
        print(f"{m['pct_active']:10.2f}% {m['prominence_db']:10.1f} {m['ratio_db']:9.1f} "
              f"{m['floor_db']:8.1f}  {os.path.basename(p)}")


if __name__ == "__main__":
    main()
