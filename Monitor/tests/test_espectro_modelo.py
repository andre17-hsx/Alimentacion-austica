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

    def test_silencio_da_el_suelo_del_logaritmo(self, tmp_path):
        """ln(0 + 1e-6) = -13.8: el valor que el modelo ve en el silencio
        digital. Es el minimo posible de la matriz y fija el extremo oscuro
        de la escala automatica."""
        wav = tmp_path / "s.wav"
        escribir_wav(wav, np.zeros(N_SAMPLES))
        salida = em.log_mel(str(wav))
        assert np.allclose(salida, np.log(1e-6), atol=1e-4)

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
