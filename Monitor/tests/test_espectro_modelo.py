"""espectro_modelo: la entrada del modelo reproducida sin TensorFlow.

Lo que se puede comprobar SIN TF es que la reimplementacion respeta las
convenciones de tf.signal que se documentan en el modulo (ventana periodica,
DC en cero, filtros triangulares sin normalizar, forma de salida) y que un tono
puro cae en la banda mel que le corresponde. La igualdad numerica con
tf_features la comprueba verificar_espectro_modelo.py en el servidor; estos
tests son la red que evita romperla sin querer al editar el modulo.
"""
import struct
import wave
import zlib

import numpy as np
import pytest

import espectro_modelo as em
from config import N_MELS, N_SAMPLES, STFT_FRAME_LENGTH, STFT_FRAME_STEP, TARGET_SR, MEL_FMIN_HZ, MEL_FMAX_HZ


def escribir_wav(ruta, senal, sr=TARGET_SR):
    pcm = (np.clip(senal, -1, 1) * 32767).astype("<i2")
    with wave.open(str(ruta), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def tono(hz, segundos=30.0, amplitud=0.5, sr=TARGET_SR):
    t = np.arange(int(segundos * sr)) / sr
    return amplitud * np.sin(2 * np.pi * hz * t)


class TestMatrizMel:
    def test_forma_y_dc_en_cero(self):
        """tf.signal deja el bin de continua a cero (bands_to_zero=1). Un STFT
        'normal' no lo hace, y es una de las diferencias que rompen la
        comparacion con TF."""
        m = em.matriz_mel()
        assert m.shape == (STFT_FRAME_LENGTH // 2 + 1, N_MELS)
        assert np.all(m[0] == 0)

    def test_filtros_triangulares_sin_normalizar(self):
        """Los filtros NO se normalizan por area: en TF los anchos de arriba
        pesan mas que los estrechos de abajo, y eso se tiene que conservar
        para que la imagen tenga el mismo balance que la entrada de la red.

        Ojo con las bandas bajas: con bins de ~43 Hz (1024 puntos a 44.1 kHz)
        y bandas mel que arrancan en 50 Hz, las primeras bandas son MAS
        ESTRECHAS que un bin y casi no atrapan nada (picos de 0.1-0.2). No es
        un fallo de aqui: tf.signal hace exactamente lo mismo, y significa
        que la red recibe sus primeras bandas casi vacias. Por eso solo se
        exige pico ~1 en la mitad alta."""
        m = em.matriz_mel()
        picos = m.max(axis=0)
        assert np.all(picos <= 1.0)
        assert np.all(picos[N_MELS // 2:] > 0.75)      # ya abarcan >= 2 bins
        assert np.all(picos[3 * N_MELS // 4:] > 0.9)   # anchos: siempre hay un bin cerca del centro
        # El area crece con la frecuencia porque los filtros se ensanchan.
        areas = m.sum(axis=0)
        assert areas[-1] > areas[0] * 5

    def test_cada_bin_util_reparte_su_peso_entre_dos_filtros_vecinos(self):
        """Los triangulos se solapan al 50 %: un bin en el centro de un filtro
        tiene peso 0 en los demas, y uno entre dos centros suma ~1 entre ambos.
        Si el reparto de bordes estuviera corrido, esto no se cumpliria."""
        m = em.matriz_mel()
        # Dentro del rango [fmin, fmax] y lejos de los extremos.
        hz = np.linspace(0, TARGET_SR / 2, m.shape[0])
        dentro = (hz > MEL_FMIN_HZ * 4) & (hz < MEL_FMAX_HZ * 0.9)
        sumas = m[dentro].sum(axis=1)
        assert np.all(sumas > 0.95) and np.all(sumas < 1.05)


class TestLogMel:
    def test_forma_de_salida_coincide_con_frames_count(self, tmp_path):
        """Es la misma formula que tf_features.frames_count(): la red espera
        exactamente ese numero de frames."""
        wav = tmp_path / "c.wav"
        escribir_wav(wav, tono(1000))
        salida = em.log_mel(str(wav))
        esperado = 1 + (N_SAMPLES - STFT_FRAME_LENGTH) // STFT_FRAME_STEP
        assert salida.shape == (esperado, N_MELS)
        assert salida.dtype == np.float32

    def test_un_tono_cae_en_su_banda_mel(self, tmp_path):
        """A 2 kHz, la banda con mas energia tiene que ser la que contiene
        2 kHz segun la escala mel HTK con los bordes de config.py. Si la
        escala o los bordes estuvieran mal, el pico caeria en otra banda."""
        wav = tmp_path / "c.wav"
        escribir_wav(wav, tono(2000))
        salida = em.log_mel(str(wav))
        banda_pico = int(np.argmax(salida.mean(axis=0)))

        bordes = np.linspace(em._hz_a_mel(MEL_FMIN_HZ), em._hz_a_mel(MEL_FMAX_HZ), N_MELS + 2)
        centros = bordes[1:-1]
        banda_esperada = int(np.argmin(np.abs(centros - em._hz_a_mel(2000))))
        assert abs(banda_pico - banda_esperada) <= 1

    def test_clip_corto_se_rellena_y_largo_se_recorta(self, tmp_path):
        """pad_or_crop del modelo: siempre N_SAMPLES, ni uno mas ni uno menos."""
        corto, largo = tmp_path / "corto.wav", tmp_path / "largo.wav"
        escribir_wav(corto, tono(1000, segundos=5))
        escribir_wav(largo, tono(1000, segundos=40))
        assert em.log_mel(str(corto)).shape == em.log_mel(str(largo)).shape

    def test_silencio_da_cero(self, tmp_path):
        """Silencio digital: ln(0 + 1e-6) = -13.8 en todas las celdas, y al
        restar la media del clip queda todo en cero. Es lo que el modelo ve."""
        wav = tmp_path / "s.wav"
        escribir_wav(wav, np.zeros(N_SAMPLES))
        salida = em.log_mel(str(wav))
        assert np.allclose(salida, 0.0, atol=1e-4)

    def test_la_ganancia_no_cambia_la_entrada(self, tmp_path):
        """El mismo audio con 10x de ganancia (otro hidrofono, otro dia) da
        la MISMA matriz: la media del clip absorbe el nivel. Sin esto la CNN
        memorizaba la ganancia de cada sesion como atajo."""
        # Ruido de fondo + tono, como un clip real: con un tono puro las
        # bandas vacias quedan en ruido de cuantizacion del int16, que no
        # escala con la ganancia, y la comparacion no mide lo que importa.
        a, b = tmp_path / "a.wav", tmp_path / "b.wav"
        rng = np.random.default_rng(0)
        senal = 0.01 * rng.normal(size=N_SAMPLES) + tono(2000, amplitud=0.02)
        escribir_wav(a, senal)
        escribir_wav(b, senal * 10)
        dif = np.abs(em.log_mel(str(a)) - em.log_mel(str(b)))
        # Unas pocas celdas al limite de la cuantizacion se apartan mas; el
        # 99% de la matriz tiene que ser identica.
        assert np.percentile(dif, 99) < 0.05

    def test_wav_corrupto_lanza_runtimeerror(self, tmp_path):
        """Es lo que /api/espectrograma convierte en 422."""
        roto = tmp_path / "roto.wav"
        roto.write_bytes(b"RIFF basura")
        with pytest.raises(RuntimeError):
            em.log_mel(str(roto))


class TestImagen:
    def test_gris_pone_la_banda_alta_arriba_y_respeta_la_escala(self):
        matriz = np.zeros((10, 4), np.float32)
        matriz[:, 3] = 5.0          # la banda MAS alta, al maximo
        gris, lo, hi = em.a_bytes_gris(matriz, vmin=0.0, vmax=5.0)
        assert gris.shape == (4, 10)           # (mels, frames)
        assert np.all(gris[0] == 255)          # primera fila = banda alta
        assert np.all(gris[-1] == 0)
        assert (lo, hi) == (0.0, 5.0)

    def test_escala_fija_recorta_en_vez_de_reescalar(self):
        """Con min/max fijos, lo que se sale se satura: es lo que hace que dos
        clips con la misma escala sean comparables a ojo."""
        matriz = np.array([[-100.0, 0.0, 100.0]], np.float32)
        gris, _, _ = em.a_bytes_gris(matriz, vmin=-1.0, vmax=1.0)
        assert list(gris[:, 0].ravel()) == [255, 128, 0]

    def test_png_valido_con_las_dimensiones_correctas(self):
        pix = np.arange(12, dtype=np.uint8).reshape(3, 4)
        png = em.png_gris(pix)
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        largo, tipo = struct.unpack(">I4s", png[8:16])
        assert tipo == b"IHDR" and largo == 13
        ancho, alto, bits, color = struct.unpack(">IIBB", png[16:26])
        assert (ancho, alto, bits, color) == (4, 3, 8, 0)
        # El IDAT descomprime a (alto x (1 byte de filtro + ancho)).
        i = png.index(b"IDAT")
        n = struct.unpack(">I", png[i - 4:i])[0]
        crudo = zlib.decompress(png[i + 4:i + 4 + n])
        assert len(crudo) == 3 * (1 + 4)
        assert crudo[1:5] == bytes([0, 1, 2, 3])


class TestCache:
    def test_reutiliza_el_resultado_para_la_misma_ruta_y_escala(self, tmp_path, monkeypatch):
        wav = tmp_path / "c.wav"
        escribir_wav(wav, tono(1000, segundos=2))
        llamadas = []
        original = em.log_mel
        monkeypatch.setattr(em, "log_mel", lambda r: (llamadas.append(r), original(r))[1])
        em._cache.clear()

        em.imagen(str(wav))
        em.imagen(str(wav))
        em.imagen(str(wav), vmin=-10.0, vmax=0.0)   # otra escala: otra entrada
        assert len(llamadas) == 2

    def test_meta_trae_lo_que_necesita_el_frontend(self, tmp_path):
        wav = tmp_path / "c.wav"
        escribir_wav(wav, tono(1000, segundos=2))
        em._cache.clear()
        _png, meta = em.imagen(str(wav))
        assert set(meta) >= {"min", "max", "frames", "mels", "fmin_hz", "fmax_hz", "frame_s"}
        assert meta["mels"] == N_MELS
        assert meta["min"] < meta["max"]


class TestConstantesDelFrontend:
    """static/espectrograma.js calcula ratio_db y la kurtosis en el navegador
    con constantes copiadas de ../Modelo/config.py. No pueden importarse desde
    JS, asi que este test lee el archivo y comprueba que siguen iguales: si
    alguien cambia una banda en config.py y no aqui, el numero del grafico
    dejaria de ser el que ve la red, en silencio."""

    @pytest.fixture
    def js(self):
        import os
        ruta = os.path.join(os.path.dirname(__file__), "..", "static", "espectrograma.js")
        with open(ruta, encoding="utf-8") as fh:
            return fh.read()

    def _lista(self, js, nombre):
        import re
        m = re.search(rf"const {nombre} = \[(\d+),\s*(\d+)\];", js)
        assert m, f"no encuentro `const {nombre} = [a, b];` en espectrograma.js"
        return (int(m.group(1)), int(m.group(2)))

    def _numero(self, js, nombre):
        import re
        m = re.search(rf"const {nombre} = (\d+);", js)
        assert m, f"no encuentro `const {nombre} = n;` en espectrograma.js"
        return int(m.group(1))

    def test_bandas_de_ratio_db(self, js):
        from config import CLICK_BAND_HZ, REFERENCE_BAND_HZ
        assert self._lista(js, "CLICK_BAND_HZ") == tuple(CLICK_BAND_HZ)
        assert self._lista(js, "REFERENCE_BAND_HZ") == tuple(REFERENCE_BAND_HZ)

    def test_duracion_del_clip(self, js):
        from config import CLIP_DURATION_S
        assert self._numero(js, "CLIP_S") == int(CLIP_DURATION_S)

    def test_nperseg_de_welch(self, js):
        """feeding_intensity usa nperseg=min(4096, len(x)); el 4096 esta fijo
        en su codigo, no en config, asi que se comprueba contra el fuente."""
        import os, re
        ruta = os.path.join(os.path.dirname(__file__), "..", "..", "Modelo",
                            "data_pipeline", "feeding_intensity.py")
        with open(ruta, encoding="utf-8") as fh:
            fuente = fh.read()
        m = re.search(r"nperseg = min\((\d+), len\(x\)\)", fuente)
        assert m, "feeding_intensity.py cambio la forma de fijar nperseg"
        assert self._numero(js, "WELCH_N") == int(m.group(1))


def senal_de_referencia():
    """30 s a 44.1 kHz: ruido gaussiano de 0.01, tono de 2 kHz de 0.02 y 60
    clicks exponenciales de 2 ms y amplitud 0.5, con semilla fija. CUANTIZADA
    a 16 bits como la deja un WAV, para que sea bit a bit lo que decodifica el
    navegador. La usa tambien la pagina de prueba del frontend."""
    sr, n = TARGET_SR, N_SAMPLES
    rng = np.random.default_rng(7)
    x = 0.01 * rng.standard_normal(n)
    t = np.arange(n) / sr
    x += 0.02 * np.sin(2 * np.pi * 2000 * t)
    for k in range(60):
        i = int(n * (k + 0.5) / 60)
        largo = int(0.002 * sr)
        x[i:i + largo] += 0.5 * np.exp(-np.arange(largo) / (0.0005 * sr)) * np.sign(rng.standard_normal(largo))
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    return pcm.astype(np.float64) / 32768.0, pcm


def referencias_del_modelo(x):
    """kurtosis (como tf_features.clip_kurtosis) y ratio_db (como
    feeding_intensity) de una senal, con el codigo del MODELO."""
    from feeding_intensity import intensity_from_array
    m = intensity_from_array(x, TARGET_SR)
    d = x.astype(np.float32) - np.float32(x.mean())
    var = float(np.mean(d * d)); m4 = float(np.mean(d ** 4))
    kurt = max(0.0, m4 / max(var, 1e-12) ** 2 - 3.0)
    return {"ratio_db": float(m["ratio_db"]), "kurtosis": kurt,
            "click_rate_hz": float(m["click_rate_hz"])}


class TestReferenciaParaElFrontend:
    """static/espectrograma.js calcula kurtosis y ratio_db en el navegador. No
    se puede importar JS desde aqui, asi que la comprobacion es en dos pasos:
    este test fija los valores que da el codigo del modelo sobre una senal
    conocida, y la pagina de prueba del frontend carga esa misma senal como
    WAV y exige los mismos numeros."""

    def test_valores_de_referencia(self):
        x, _pcm = senal_de_referencia()
        r = referencias_del_modelo(x)
        print(f"\nREFERENCIA  ratio_db={r['ratio_db']:.4f}  kurtosis={r['kurtosis']:.3f}  "
              f"click_rate_hz={r['click_rate_hz']:.2f}")
        assert np.isfinite(r["ratio_db"]) and np.isfinite(r["kurtosis"])
        # Con 60 clicks fuertes la kurtosis tiene que estar muy por encima de
        # la de ruido gaussiano puro (0): si esto baja a un digito, la senal
        # de referencia ya no ejercita lo que se quiere comparar.
        assert r["kurtosis"] > 30
