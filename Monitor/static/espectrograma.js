/* Espectrograma del clip que hay en el reproductor.
 *
 * Se dibuja ENTERO y de una vez, no en vivo mientras suena: la idea es mirar
 * los 30 s completos y reconocer de un vistazo la banda del aireador o los
 * chasquidos de alimentacion, que es como se revisan los audios a mano. Un
 * analizador en tiempo real solo muestra el instante que se esta oyendo y
 * obliga a escuchar el clip entero para ver su forma.
 *
 * Todo pasa en el navegador. El servidor sigue sirviendo el mismo .wav de
 * /api/audio y no gana ninguna dependencia: el dashboard se puede seguir
 * levantando con Flask + PyMySQL, sin numpy ni TensorFlow. Por eso la FFT esta
 * escrita aqui a mano en vez de traer una libreria.
 *
 * Esto NO es lo que ve el modelo. Es, a proposito, la MISMA representacion que
 * da Audacity, que es la referencia con la que se revisan estos audios a mano:
 * nivel en dBFS, eje de frecuencia lineal, y un mapeo de color fijo con dos
 * perillas -- Gain y Range -- sin auto-contraste ni normalizacion por banda.
 *
 * Se probo a "mejorarlo" restandole a cada banda su piso de ruido para que el
 * fondo saliera mas oscuro. Se veia peor y, sobre todo, distinto de Audacity:
 * en una imagen procesada asi, el ojo entrenado en Audacity ya no puede
 * comparar lo que ve aqui con lo que ve alla. Si algun dia se vuelve a
 * intentar, que sea como una opcion aparte y no como el comportamiento normal.
 */
'use strict';

window.Monitor = window.Monitor || {};
window.Monitor.Espectrograma = (function () {

  /* Todos estos valores son los de las preferencias de Audacity
     (Spectrograms), con sus mismos nombres, para que sean comparables perilla
     a perilla con lo que se ve alla. */

  // "Tamano de ventana" y "Factor de relleno cero".
  //
  // Se analizan N_VENTANA muestras con ventana Hann, pero la FFT se hace sobre
  // N_VENTANA * RELLENO_CERO puntos, rellenando el resto con ceros. El relleno
  // NO agrega informacion -- la resolucion real la sigue fijando la ventana --
  // pero interpola la curva entre bins, y eso es lo que quita el aspecto
  // escalonado y deja la imagen suave.
  const N_VENTANA = 2048;
  const RELLENO_CERO = 2;
  const N_FFT = N_VENTANA * RELLENO_CERO;

  // "Gain" y "Range", en dB. El nivel se mide en dBFS (0 dB = fondo de escala)
  // y se pinta la franja que va de -(Range) a 0 tras sumarle el Gain. Son las
  // dos perillas que se tocan en Audacity cuando una grabacion se ve muy
  // apagada o muy saturada, y aqui significan exactamente lo mismo:
  //   mas GAIN  -> todo mas brillante (util con hidrofonos, que graban bajo)
  //   mas RANGE -> mas niveles visibles, imagen mas suave y con mas fondo
  //
  // Con 20/80 (los valores por defecto de Audacity) las lineas de los
  // hidrofonos casi no se veian: graban bajo y todo caia en la parte oscura de
  // la paleta. Se subio el Gain y se acorto el Range para ganar contraste.
  const GAIN_DB = 35;
  const RANGE_DB = 65;

  // "Frecuencia minima / maxima", en Hz. El tope se recorta al Nyquist real
  // del archivo (22050 Hz a 44.1 kHz).
  //
  // F_MIN es 1 y no 0 porque la escala mel se recorre en el eje mel, y aunque
  // mel(0) existe, arrancar en 1 Hz es lo que hay configurado en Audacity.
  const F_MIN = 1;
  const F_MAX = 20000;

  /* --- escala MEL ---
     La que usa Audacity en estas preferencias. Comprime los agudos y le da
     mas alto a los graves y medios, que es donde vive lo que interesa aqui,
     sin el estiramiento brutal que hace la escala logaritmica cerca de cero.
     Formula estandar, la misma de Audacity. */
  const aMel = hz => 2595 * Math.log10(1 + hz / 700);
  const deMel = m => 700 * (Math.pow(10, m / 2595) - 1);

  /* --- FFT ---
     Cooley-Tukey radix-2 in-place sobre arreglos separados de parte real e
     imaginaria. Solo se usa con N_FFT potencia de 2. */

  function fft(re, im) {
    const n = re.length;

    // Reordenado bit-reverso: deja las muestras en el orden que la etapa
    // iterativa de abajo espera encontrarlas.
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) {
        let t = re[i]; re[i] = re[j]; re[j] = t;
        t = im[i]; im[i] = im[j]; im[j] = t;
      }
    }

    for (let largo = 2; largo <= n; largo <<= 1) {
      const ang = -2 * Math.PI / largo;
      const wRe = Math.cos(ang), wIm = Math.sin(ang);
      for (let i = 0; i < n; i += largo) {
        let curRe = 1, curIm = 0;
        for (let j = 0; j < largo / 2; j++) {
          const a = i + j, b = i + j + largo / 2;
          const tRe = re[b] * curRe - im[b] * curIm;
          const tIm = re[b] * curIm + im[b] * curRe;
          re[b] = re[a] - tRe; im[b] = im[a] - tIm;
          re[a] += tRe;        im[a] += tIm;
          const nuevoRe = curRe * wRe - curIm * wIm;
          curIm = curRe * wIm + curIm * wRe;
          curRe = nuevoRe;
        }
      }
    }
  }

  function hann(n) {
    const w = new Float32Array(n);
    for (let i = 0; i < n; i++) w[i] = 0.5 * (1 - Math.cos(2 * Math.PI * i / (n - 1)));
    return w;
  }

  /* --- lectura del wav ---
   *
   * decodeAudioData REMUESTREA el audio a la frecuencia del AudioContext, que
   * es la de la tarjeta de sonido (48 kHz en la mayoria de los equipos). Un
   * clip a 44.1 kHz salia con 1 440 000 muestras en vez de 1 323 000, y con
   * los clicks -- transitorios de 2 ms -- interpolados: la kurtosis daba 125
   * donde el modelo ve 92, y ratio_db se corria 0.04 dB. Decodificando con un
   * OfflineAudioContext creado A LA FRECUENCIA DEL ARCHIVO no hay remuestreo y
   * las muestras son las mismas que lee audio_io.load_wav (int16 / 32768).
   *
   * Para saber esa frecuencia antes de decodificar se recorre el RIFF hasta el
   * bloque "fmt ". Se recorre y no se lee en un desplazamiento fijo porque los
   * exports de ULTRAMIX traen bloques de metadatos delante.
   */
  function frecuenciaDelWav(bytes) {
    const v = new DataView(bytes);
    if (bytes.byteLength < 12 || v.getUint32(0, false) !== 0x52494646) return null;  // "RIFF"
    let pos = 12;
    while (pos + 8 <= bytes.byteLength) {
      const id = v.getUint32(pos, false), largo = v.getUint32(pos + 4, true);
      if (id === 0x666d7420) return v.getUint32(pos + 12, true);                  // "fmt "
      pos += 8 + largo + (largo & 1);                                             // los bloques van alineados a 2
    }
    return null;
  }

  async function decodificar(bytes) {
    const sr = frecuenciaDelWav(bytes) || 44100;
    // OfflineAudioContext no necesita gesto del usuario ni toca la cadena de
    // reproduccion, y admite decodeAudioData igual que el contexto normal.
    const ctx = new OfflineAudioContext(1, 1, sr);
    return ctx.decodeAudioData(bytes);
  }

  /* --- senal mono ---
     Una sola vez por clip; las cuatro vistas parten de aqui. */
  function aMono(buffer) {
    // Mono: los hidrofonos son de un canal, pero si llegara un wav estereo se
    // promedian en vez de descartar un canal en silencio.
    const canales = buffer.numberOfChannels;
    const n = buffer.length;
    const muestras = new Float32Array(n);
    for (let c = 0; c < canales; c++) {
      const datos = buffer.getChannelData(c);
      for (let i = 0; i < n; i++) muestras[i] += datos[i] / canales;
    }
    return { muestras, sr: buffer.sampleRate, duracion: buffer.duration };
  }

  /* --- calculo ---
     Devuelve una matriz de magnitudes en dB: `columnas` instantes por
     N_FFT/2 bins de frecuencia. */
  function calcular(senal, columnas) {
    const señal = senal.muestras;
    const n = señal.length;

    // El salto se elige para que salgan justo las columnas que caben en el
    // canvas. Calcular muchas mas y luego tirarlas seria trabajo perdido, y en
    // un clip de 30 s a 44.1 kHz eso son millones de operaciones de mas.
    const salto = Math.max(1, Math.floor((n - N_VENTANA) / columnas));
    const bins = N_FFT / 2;
    const ventana = hann(N_VENTANA);
    const magnitudes = new Float32Array(columnas * bins);
    const re = new Float32Array(N_FFT), im = new Float32Array(N_FFT);

    for (let col = 0; col < columnas; col++) {
      const inicio = col * salto;
      // Solo las primeras N_VENTANA posiciones llevan senal; el resto son los
      // ceros del relleno, que hay que volver a poner en cada pasada porque el
      // arreglo se reutiliza y la FFT anterior lo dejo escrito entero.
      for (let i = 0; i < N_VENTANA; i++) {
        const m = inicio + i;
        re[i] = m < n ? señal[m] * ventana[i] : 0;
        im[i] = 0;
      }
      re.fill(0, N_VENTANA);
      im.fill(0, N_VENTANA);

      fft(re, im);
      for (let k = 0; k < bins; k++) {
        const p = re[k] * re[k] + im[k] * im[k];
        // A dBFS: 0 dB es fondo de escala, como en Audacity. El factor 4 sobre
        // N_VENTANA -- la ventana, NO la longitud de la FFT -- compensa la
        // ganancia coherente de Hann (0.5) y el reparto de la energia de un
        // tono real entre las frecuencias + y -, de modo que una senoide de
        // amplitud 1.0 marque 0 dB. Usar N_FFT aqui restaria 6 dB por cada
        // duplicacion del relleno cero, que no cambia la senal en absoluto.
        // El +1e-12 evita que un bin exactamente en cero de -Infinity.
        magnitudes[col * bins + k] =
          20 * Math.log10(4 * Math.sqrt(p) / N_VENTANA + 1e-12);
      }
    }

    return { magnitudes, columnas, bins, sr: senal.sr, duracion: senal.duracion };
  }

  /* --- vista "Onda": forma de onda y kurtosis ---
   *
   * La kurtosis es una de las tres features auxiliares que recibe la red y la
   * que resolvio un falso positivo documentado (eating=0.97 con kurtosis 46.9,
   * frente a 397-708 en eating real). En la forma de onda se ve a ojo lo que
   * ese numero mide: alimentacion = picos afilados y aislados sobre un fondo
   * bajo; forrajeo de fondo = ruido denso sin picos.
   *
   * Se calcula IGUAL que tf_features.clip_kurtosis: Fisher (m4/var^2 - 3),
   * recortada en 0, sobre la senal rellenada con ceros hasta CLIP_S segundos
   * como hace pad_or_crop. Sin el relleno, un clip de 29.8 s daria un valor
   * ligeramente distinto del que ve el modelo.
   */
  const CLIP_S = 30;   // CLIP_DURATION_S de ../Modelo/config.py

  function calcularOnda(senal, columnas) {
    const x = senal.muestras;
    const nModelo = Math.round(CLIP_S * senal.sr);
    const n = Math.min(x.length, nModelo);

    // Momentos en doble precision: la varianza de un clip normal es ~1e-7 y
    // elevarla al cuadrado en float32 pierde demasiado.
    let suma = 0;
    for (let i = 0; i < n; i++) suma += x[i];
    const media = suma / nModelo;              // los ceros del relleno cuentan
    let m2 = 0, m4 = 0, pico = 0;
    for (let i = 0; i < n; i++) {
      const d = x[i] - media, d2 = d * d;
      m2 += d2; m4 += d2 * d2;
      const a = Math.abs(x[i]);
      if (a > pico) pico = a;
    }
    // Las muestras de relleno valen 0, asi que su desvio es -media.
    const relleno = nModelo - n;
    m2 += relleno * media * media;
    m4 += relleno * media * media * media * media;
    m2 /= nModelo; m4 /= nModelo;
    const varSegura = Math.max(m2, 1e-12);
    const kurtosis = Math.max(0, m4 / (varSegura * varSegura) - 3);

    // Envolvente min/max por columna: es el oscilograma clasico, y con 30 s
    // en ~1000 columnas cada una resume ~1300 muestras.
    const mins = new Float32Array(columnas), maxs = new Float32Array(columnas);
    const porCol = x.length / columnas;
    for (let c = 0; c < columnas; c++) {
      const ini = Math.floor(c * porCol), fin = Math.min(x.length, Math.floor((c + 1) * porCol));
      let lo = Infinity, hi = -Infinity;
      for (let i = ini; i < fin; i++) { if (x[i] < lo) lo = x[i]; if (x[i] > hi) hi = x[i]; }
      mins[c] = lo === Infinity ? 0 : lo;
      maxs[c] = hi === -Infinity ? 0 : hi;
    }
    return { mins, maxs, columnas, kurtosis, log1pKurtosis: Math.log1p(kurtosis),
             pico, duracion: senal.duracion };
  }

  function pintarOnda(canvas, onda) {
    canvas.width = onda.columnas;
    const alto = canvas.height, medio = alto / 2;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#04031b';
    ctx.fillRect(0, 0, canvas.width, alto);

    // Escala vertical al pico del clip, no a +-1: los hidrofonos graban muy
    // bajo y a escala fija la onda seria una raya. Lo que interesa es la
    // FORMA (picos contra fondo), y esa no depende de la escala.
    const escala = onda.pico > 0 ? (medio - 4) / onda.pico : 1;
    ctx.fillStyle = 'rgb(212, 68, 73)';
    for (let c = 0; c < onda.columnas; c++) {
      const y1 = medio - onda.maxs[c] * escala, y2 = medio - onda.mins[c] * escala;
      ctx.fillRect(c, Math.min(y1, y2), 1, Math.max(1, Math.abs(y2 - y1)));
    }
    ctx.fillStyle = 'rgba(255,255,255,.25)';
    ctx.fillRect(0, Math.round(medio), canvas.width, 1);
  }

  /* --- vista "Espectro": espectro promedio y ratio_db ---
   *
   * ratio_db es otra feature auxiliar de la red: energia en la banda de los
   * clicks (CLICK_BAND_HZ) contra una banda de referencia (REFERENCE_BAND_HZ),
   * en dB. Es un cociente, y eso tiene un modo de fallo documentado
   * (feeding_intensity.py): un tono de un equipo dentro de la banda de
   * referencia hundio ratio_db a -6.6 dB en un clip con eating confirmado y
   * 16 clicks/s. En este grafico ese tono es un pico dentro de la franja
   * sombreada -- se ve al instante.
   *
   * Se calcula IGUAL que feeding_intensity.intensity_from_array: Welch con
   * nperseg=4096, solape 50 %, Hann periodica y media restada por segmento
   * (el detrend por defecto de scipy), sumando la PSD de cada banda. La
   * constante de escala de la PSD se cancela en el cociente, asi que aqui se
   * omite y la curva se muestra en dB relativos.
   *
   * Las bandas TIENEN que coincidir con ../Modelo/config.py; hay un test en
   * Python (test_espectro_modelo.py) que lee este archivo y lo comprueba.
   */
  const CLICK_BAND_HZ = [5000, 12000];
  const REFERENCE_BAND_HZ = [1000, 3000];
  const WELCH_N = 4096;

  function calcularEspectro(senal) {
    const x = senal.muestras, sr = senal.sr;
    const n = Math.min(WELCH_N, x.length);
    const paso = n >> 1;
    const ventana = new Float32Array(n);
    for (let i = 0; i < n; i++) ventana[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / n);

    const bins = (n >> 1) + 1;
    const pxx = new Float64Array(bins);
    const re = new Float32Array(n), im = new Float32Array(n);
    let segmentos = 0;
    for (let ini = 0; ini + n <= x.length; ini += paso, segmentos++) {
      let media = 0;
      for (let i = 0; i < n; i++) media += x[ini + i];
      media /= n;
      for (let i = 0; i < n; i++) { re[i] = (x[ini + i] - media) * ventana[i]; im[i] = 0; }
      fft(re, im);
      for (let k = 0; k < bins; k++) pxx[k] += re[k] * re[k] + im[k] * im[k];
    }
    if (segmentos === 0) return null;
    for (let k = 0; k < bins; k++) pxx[k] /= segmentos;

    const hzDeBin = k => k * sr / n;
    const sumaBanda = ([lo, hi]) => {
      let s = 0;
      for (let k = 0; k < bins; k++) { const f = hzDeBin(k); if (f >= lo && f < hi) s += pxx[k]; }
      return s;
    };
    const clickP = sumaBanda(CLICK_BAND_HZ), refP = sumaBanda(REFERENCE_BAND_HZ);
    const ratioDb = 10 * Math.log10((clickP + 1e-20) / (refP + 1e-20));

    const db = new Float32Array(bins);
    for (let k = 0; k < bins; k++) db[k] = 10 * Math.log10(pxx[k] + 1e-20);
    return { db, bins, sr, n, ratioDb, segmentos };
  }

  const ESPECTRO_F_MIN = 100, ESPECTRO_F_MAX = 20000;

  function pintarEspectro(canvas, esp, anchoPx) {
    canvas.width = anchoPx;
    const ancho = canvas.width, alto = canvas.height;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#04031b';
    ctx.fillRect(0, 0, ancho, alto);

    // Eje x logaritmico: las dos bandas de ratio_db (1-3 kHz y 5-12 kHz) salen
    // con anchos comparables, y un tono de 1.6 kHz no queda aplastado.
    const lMin = Math.log(ESPECTRO_F_MIN), lMax = Math.log(Math.min(ESPECTRO_F_MAX, esp.sr / 2));
    const xDeHz = hz => (Math.log(Math.max(hz, ESPECTRO_F_MIN)) - lMin) / (lMax - lMin) * ancho;

    // Rango vertical: del percentil 5 al maximo, con margen. Fijarlo al
    // minimo absoluto dejaria la curva pegada arriba por culpa de los bins
    // casi vacios de los extremos.
    const visibles = [];
    for (let k = 1; k < esp.bins; k++) {
      const f = k * esp.sr / esp.n;
      if (f >= ESPECTRO_F_MIN && f <= ESPECTRO_F_MAX) visibles.push(esp.db[k]);
    }
    const orden = Float32Array.from(visibles).sort();
    const dbLo = orden[Math.floor(orden.length * 0.05)] - 3;
    const dbHi = orden[orden.length - 1] + 3;
    const yDeDb = d => alto - (d - dbLo) / (dbHi - dbLo) * alto;

    // Bandas sombreadas ANTES de la curva, para que queden debajo.
    const sombrear = ([lo, hi], color, etiqueta) => {
      const x0 = xDeHz(lo), x1 = xDeHz(hi);
      ctx.fillStyle = color;
      ctx.fillRect(x0, 0, x1 - x0, alto);
      ctx.fillStyle = 'rgba(255,255,255,.7)';
      ctx.font = '11px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(etiqueta, (x0 + x1) / 2, 14);
    };
    sombrear(REFERENCE_BAND_HZ, 'rgba(120,140,255,.16)', 'fondo de comparación 1–3 kHz');
    sombrear(CLICK_BAND_HZ, 'rgba(255,190,80,.16)', 'clicks del camarón 5–12 kHz');

    // Rejilla de frecuencias, con etiquetas dentro del canvas. Como el ancho
    // del canvas es el ancho real en pixeles, el texto no se estira.
    ctx.strokeStyle = 'rgba(255,255,255,.12)';
    ctx.fillStyle = 'rgba(255,255,255,.55)';
    ctx.font = '10px system-ui, sans-serif';
    ctx.textAlign = 'center';
    for (const hz of [100, 200, 500, 1000, 2000, 5000, 10000, 20000]) {
      if (hz < ESPECTRO_F_MIN || hz > esp.sr / 2) continue;
      const x = xDeHz(hz);
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, alto - 14); ctx.stroke();
      ctx.fillText(hz >= 1000 ? (hz / 1000) + 'k' : String(hz), x, alto - 3);
    }

    // La curva.
    ctx.strokeStyle = 'rgb(250, 178, 96)';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    let primero = true;
    for (let k = 1; k < esp.bins; k++) {
      const f = k * esp.sr / esp.n;
      if (f < ESPECTRO_F_MIN || f > ESPECTRO_F_MAX) continue;
      const x = xDeHz(f), y = yDeDb(esp.db[k]);
      if (primero) { ctx.moveTo(x, y); primero = false; } else ctx.lineTo(x, y);
    }
    ctx.stroke();
    return { dbLo, dbHi };
  }

  /* --- color ---
     Aproximacion del esquema "Color (Roseus)" de Audacity, muestreado en 9
     puntos e interpolado: azul muy oscuro -> violeta -> magenta -> rojo ->
     naranja -> crema. Es una aproximacion, no la tabla exacta de 256 entradas
     de Audacity, asi que un tono concreto puede salir un pelo distinto; el
     recorrido y el orden de claridad si son los mismos.

     Se usa una paleta secuencial y perceptualmente ordenada a proposito: con
     un arcoiris, saltos de color que no corresponden a saltos de energia hacen
     ver bandas donde no las hay. */
  const PALETA = [
    [4, 3, 27], [30, 10, 66], [62, 13, 98], [98, 17, 110],
    [136, 25, 106], [176, 41, 92], [212, 68, 73], [238, 114, 58],
    [250, 178, 96], [253, 231, 175],
  ];

  function color(t) {
    const x = Math.max(0, Math.min(1, t)) * (PALETA.length - 1);
    const i = Math.min(PALETA.length - 2, Math.floor(x));
    const f = x - i;
    const a = PALETA[i], b = PALETA[i + 1];
    return [a[0] + (b[0] - a[0]) * f,
            a[1] + (b[1] - a[1]) * f,
            a[2] + (b[2] - a[2]) * f];
  }

  /* --- pintado --- */
  function pintar(canvas, datos) {
    const ancho = datos.columnas;
    const alto = canvas.height;
    canvas.width = ancho;

    const ctx = canvas.getContext('2d');
    const img = ctx.createImageData(ancho, alto);
    const nyquist = datos.sr / 2;
    const fMax = Math.min(F_MAX, nyquist);

    // Eje de frecuencia en MEL: se reparte por igual el rango en mel, no en Hz.
    const melMin = aMel(F_MIN), melMax = aMel(fMax);
    const hzDeFila = y => deMel(melMin + (melMax - melMin) * (1 - y / (alto - 1)));
    const binDeHz = hz => Math.max(0, Math.min(datos.bins - 1,
                                   Math.round(hz / nyquist * datos.bins)));

    for (let y = 0; y < alto; y++) {
      // y=0 es arriba y ahi va la frecuencia MAS ALTA. Los limites de cada
      // franja son los puntos medios hacia las filas vecinas, para que se
      // toquen sin solaparse.
      const desde = binDeHz(hzDeFila(Math.min(alto - 1, y + 0.5)));
      const hasta = Math.max(desde, binDeHz(hzDeFila(Math.max(0, y - 0.5))));
      const cuantos = hasta - desde + 1;

      for (let x = 0; x < ancho; x++) {
        const base = x * datos.bins;
        // PROMEDIO de los bins que caen en la fila, no el maximo. Es lo que
        // hace Audacity, y promediar atenua el moteado del ruido; quedarse con
        // el maximo lo realza, porque de cada grupo elige siempre el pico.
        let suma = 0;
        for (let k = desde; k <= hasta; k++) suma += datos.magnitudes[base + k];

        // Mapeo de Audacity: al nivel en dBFS se le suma el Gain y se estira
        // la franja [-Range, 0] sobre la paleta. Lo que quede por debajo de
        // -Range es fondo; lo que pase de 0, satura.
        const db = suma / cuantos + GAIN_DB;
        const [r, g, b] = color((db + RANGE_DB) / RANGE_DB);
        const p = (y * ancho + x) * 4;
        img.data[p] = r; img.data[p + 1] = g; img.data[p + 2] = b; img.data[p + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  /* --- vista "Modelo": la entrada de la red ---
     Llega de /api/espectrograma como PNG en escala de grises (128 filas = las
     bandas mel, con la mas alta arriba) y la escala en cabeceras. El color se
     pone aqui con la misma paleta que la vista Audacity, para que las dos se
     lean igual y el contraste se pueda tocar sin volver a pedir la imagen. */
  async function cargarModelo(id) {
    const resp = await fetch('/api/espectrograma?id=' + encodeURIComponent(id));
    if (!resp.ok) {
      let detalle = '';
      try { detalle = (await resp.json()).error || ''; } catch (e) { /* sin cuerpo */ }
      throw new Error(detalle || ('el servidor respondio ' + resp.status));
    }
    const meta = {
      min: parseFloat(resp.headers.get('X-Espectro-Min')),
      max: parseFloat(resp.headers.get('X-Espectro-Max')),
      frames: parseInt(resp.headers.get('X-Espectro-Frames'), 10),
      mels: parseInt(resp.headers.get('X-Espectro-Mels'), 10),
      fmin: parseFloat(resp.headers.get('X-Espectro-Fmin-Hz')),
      fmax: parseFloat(resp.headers.get('X-Espectro-Fmax-Hz')),
      frameS: parseFloat(resp.headers.get('X-Espectro-Frame-S')),
    };
    const bitmap = await createImageBitmap(await resp.blob());
    // Se leen los grises una vez y se guarda la matriz, no el bitmap: asi
    // repintar (p. ej. al cambiar de modo y volver) no toca la imagen.
    const lienzo = document.createElement('canvas');
    lienzo.width = bitmap.width; lienzo.height = bitmap.height;
    const c2 = lienzo.getContext('2d');
    c2.drawImage(bitmap, 0, 0);
    const px = c2.getImageData(0, 0, bitmap.width, bitmap.height).data;
    const gris = new Uint8Array(bitmap.width * bitmap.height);
    for (let i = 0; i < gris.length; i++) gris[i] = px[i * 4];
    return { gris, ancho: bitmap.width, alto: bitmap.height, meta,
             duracion: meta.frames * meta.frameS };
  }

  function pintarMel(canvas, m) {
    // Una columna por frame del modelo (1291 en un clip de 30 s): el canvas
    // se estira por CSS, asi que no hace falta remuestrear en el tiempo.
    canvas.width = m.ancho;
    const alto = canvas.height;
    const ctx = canvas.getContext('2d');
    const img = ctx.createImageData(m.ancho, alto);
    for (let y = 0; y < alto; y++) {
      // Cada fila del canvas toma la banda mel que le toca; 128 bandas en
      // 220 px es casi 1:1, sin promediar.
      const banda = Math.min(m.alto - 1, Math.floor(y / alto * m.alto));
      for (let x = 0; x < m.ancho; x++) {
        const [r, g, b] = color(m.gris[banda * m.ancho + x] / 255);
        const p = (y * m.ancho + x) * 4;
        img.data[p] = r; img.data[p + 1] = g; img.data[p + 2] = b; img.data[p + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  /* --- etiquetas del eje ---
     Van en un elemento aparte y no dibujadas dentro del canvas: el canvas se
     estira por CSS para ocupar el ancho disponible, y un texto pintado dentro
     se estiraria con el.

     `fmin`/`fmax` cambian con la vista: Audacity arranca en 1 Hz y el modelo
     en MEL_FMIN_HZ (50 Hz). Las dos son escala mel, asi que la misma marca no
     cae a la misma altura en una y otra. */
  function etiquetasHz(fmin, fmax) {
    // Las marcas se colocan segun su posicion en MEL, no en Hz: en este eje
    // 10 kHz no cae a media altura sino bastante mas arriba.
    const melMin = aMel(fmin), melMax = aMel(fmax);
    return [100, 500, 1000, 2000, 5000, 10000, 20000]
      .filter(hz => hz >= fmin && hz <= fmax)
      .map(hz => ({
        hz,
        texto: hz >= 1000 ? (hz / 1000) + 'k' : String(hz),
        arribaPct: (1 - (aMel(hz) - melMin) / (melMax - melMin)) * 100,
      }));
  }

  /* --- API ---
   *
   * `crear` devuelve un objeto con mostrar(id)/ocultar(). La vista Audacity
   * decodifica el wav de /api/audio -- el mismo que suena en el reproductor --
   * y la vista Modelo pide /api/espectrograma. Las dos por id de fila, nunca
   * por ruta.
   */
  const CLAVE_MODO = 'monitor_espectro_modo';

  function crear(opciones) {
    const cfg = opciones || {};
    const panel = document.getElementById('espectro-panel');
    const canvas = document.getElementById('espectro-canvas');
    const estado = document.getElementById('espectro-estado');
    const ejeY = document.getElementById('espectro-eje');
    const cursor = document.getElementById('espectro-cursor');
    const selectorModo = document.getElementById('espectro-modo');
    const rango = document.getElementById('espectro-rango');
    if (!panel || !canvas) return null;

    let idActual = null, textoActual = '';
    let peticion = 0;      // descarta respuestas de clips ya abandonados
    let duracion = 0;
    const MODOS = ['audacity', 'modelo', 'onda', 'espectro'];
    const guardado = localStorage.getItem(CLAVE_MODO);
    let modo = MODOS.includes(guardado) ? guardado : 'audacity';

    // Lo ya calculado para el clip actual, por vista. Cambiar de vista y
    // volver no recalcula ni vuelve a pedir nada. `senal` es el audio
    // decodificado, comun a Audacity, Onda y Espectro: se descarga una vez.
    const vacio = () => ({ senal: null, audacity: null, modelo: null, onda: null, espectro: null });
    let listo = vacio();

    function pintarEje(fmin, fmax) {
      ejeY.innerHTML = etiquetasHz(fmin, fmax)
        .map(e => `<span style="top:${e.arribaPct.toFixed(1)}%">${e.texto}</span>`)
        .join('');
    }

    function sincronizarModo() {
      if (selectorModo) {
        for (const b of selectorModo.querySelectorAll('button')) {
          b.classList.toggle('activo', b.dataset.modo === modo);
          b.setAttribute('aria-pressed', String(b.dataset.modo === modo));
        }
      }
      if (rango) rango.textContent = '';
    }

    function aviso(texto) {
      estado.hidden = false;
      estado.textContent = texto;
    }

    /* Pinta el clip actual en la vista activa, pidiendo los datos si aun no
       estan. Es la unica funcion que toca el canvas, asi que cambiar de clip
       y cambiar de vista pasan por el mismo camino. */
    async function renderizar() {
      if (idActual === null) {
        aviso('Selecciona una fila para ver su espectrograma');
        return;
      }
      const mio = ++peticion;
      const id = idActual;
      const nombre = textoActual ? ' de ' + textoActual : '';

      try {
        cursor.hidden = false;
        if (modo === 'audacity') {
          if (!listo.audacity) {
            aviso('Calculando espectrograma' + nombre + '...');
            const senal = await obtenerSenal(id, mio);
            if (mio !== peticion) return;
            listo.audacity = calcular(senal, columnasDisponibles());
          }
          const d = listo.audacity;
          duracion = d.duracion;
          pintar(canvas, d);
          pintarEje(F_MIN, F_MAX);
          if (rango) rango.textContent = `Gain ${GAIN_DB} dB · Range ${RANGE_DB} dB`;

        } else if (modo === 'modelo') {
          if (!listo.modelo) {
            aviso('Pidiendo al servidor la entrada del modelo' + nombre + '...');
            const m = await cargarModelo(id);
            if (mio !== peticion) return;
            listo.modelo = m;
          }
          const m = listo.modelo;
          duracion = m.duracion;
          pintarMel(canvas, m);
          pintarEje(m.meta.fmin, m.meta.fmax);
          // ln de la energia mel: es la unidad en la que la red ve los datos.
          // Se muestra para poder saber si dos clips comparten escala.
          if (rango) rango.textContent =
            `${m.meta.mels} bandas mel · escala ln ${m.meta.min.toFixed(1)} … ${m.meta.max.toFixed(1)} (propia del clip)`;

        } else if (modo === 'onda') {
          if (!listo.onda) {
            aviso('Calculando forma de onda' + nombre + '...');
            const senal = await obtenerSenal(id, mio);
            if (mio !== peticion) return;
            listo.onda = calcularOnda(senal, columnasDisponibles());
          }
          const o = listo.onda;
          duracion = o.duracion;
          pintarOnda(canvas, o);
          ejeY.innerHTML = `<span style="top:2%">+${o.pico.toFixed(3)}</span>`
                         + `<span style="top:50%">0</span>`
                         + `<span style="top:98%">−${o.pico.toFixed(3)}</span>`;
          // La cruda es la comparable con los valores documentados (46.9 vs
          // 397-708); log1p es la que entra a la red.
          if (rango) rango.textContent =
            `kurtosis ${o.kurtosis.toFixed(1)} · log1p ${o.log1pKurtosis.toFixed(2)} (lo que recibe la red) · pico ${o.pico.toFixed(3)}`;

        } else {
          if (!listo.espectro) {
            aviso('Calculando espectro promedio' + nombre + '...');
            const senal = await obtenerSenal(id, mio);
            if (mio !== peticion) return;
            listo.espectro = calcularEspectro(senal);
            if (!listo.espectro) throw new Error('clip demasiado corto');
          }
          const e = listo.espectro;
          // No hay eje de tiempo: el cabezal y el clic-para-saltar no aplican.
          duracion = 0;
          cursor.hidden = true;
          const { dbLo, dbHi } = pintarEspectro(canvas, e, columnasDisponibles());
          ejeY.innerHTML = `<span style="top:2%">${dbHi.toFixed(0)} dB</span>`
                         + `<span style="top:50%">${((dbHi + dbLo) / 2).toFixed(0)}</span>`
                         + `<span style="top:98%">${dbLo.toFixed(0)}</span>`;
          const signo = e.ratioDb >= 0 ? '+' : '';
          if (rango) rango.textContent =
            `ratio_db ${signo}${e.ratioDb.toFixed(2)} dB = clicks del camarón (5–12 kHz) frente al fondo de comparación (1–3 kHz)`;
        }
        estado.hidden = true;
      } catch (e) {
        if (mio !== peticion) return;
        aviso('No se pudo dibujar el espectrograma: ' + e.message);
      }
    }

    function columnasDisponibles() {
      return Math.max(400, Math.min(1600, panel.clientWidth || 900));
    }

    /* Descarga y decodifica el wav, una vez por clip. Lo comparten Audacity,
       Onda y Espectro; la vista Modelo no lo necesita porque su imagen llega
       ya calculada del servidor. */
    async function obtenerSenal(id, mio) {
      if (listo.senal) return listo.senal;

      if (!window.OfflineAudioContext) throw new Error('este navegador no tiene Web Audio');
      const resp = await fetch('/api/audio?id=' + encodeURIComponent(id));
      if (!resp.ok) throw new Error('no se pudo descargar el clip');
      const bruto = await resp.arrayBuffer();

      // Se entregan los bytes ANTES de decodificar, y por dos razones. Una:
      // decodeAudioData DESACOPLA el ArrayBuffer que recibe, asi que despues
      // ya no sirve para nada. Dos: quien escucha esto puede darselos al
      // <audio> y ahorrarse una segunda descarga del mismo clip -- medido,
      // son 2.5 MB por clip de 30 s que el navegador no reutiliza solo.
      if (mio === peticion && cfg.onBytes) cfg.onBytes(id, bruto);

      // decodeAudioData desacopla `bruto`, asi que el Blob de arriba tuvo que
      // copiarlo antes.
      const buffer = await decodificar(bruto);
      if (mio !== peticion) return null;
      listo.senal = aMono(buffer);
      return listo.senal;
    }

    function mostrar(id, texto) {
      panel.hidden = false;
      sincronizarModo();

      // Panel abierto sin clip: se puede dejar fijo desde el primer momento y
      // que cada clip que se seleccione se pinte solo, sin volver a pulsar.
      if (id === null || id === undefined) {
        peticion++;
        idActual = null;
        listo = vacio();
        aviso('Selecciona una fila para ver su espectrograma');
        return;
      }
      if (id === idActual) return;      // ya esta pintado

      idActual = id;
      textoActual = texto || '';
      listo = vacio();
      cursor.style.left = '0%';
      renderizar();
    }

    if (selectorModo) {
      selectorModo.addEventListener('click', (ev) => {
        const b = ev.target.closest('button[data-modo]');
        if (!b || b.dataset.modo === modo) return;
        modo = b.dataset.modo;
        localStorage.setItem(CLAVE_MODO, modo);
        sincronizarModo();
        cursor.style.left = '0%';
        renderizar();
      });
    }
    sincronizarModo();
    pintarEje(F_MIN, F_MAX);

    function ocultar() {
      panel.hidden = true;
    }

    function limpiar() {
      idActual = null;
      textoActual = '';
      listo = vacio();
      peticion++;
      duracion = 0;
      cursor.style.left = '0%';
      cursor.hidden = false;
      if (rango) rango.textContent = '';
      canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
    }

    /* Cabezal de reproduccion. Se mueve con el <audio>, para poder relacionar
       lo que se oye con lo que se ve -- que es justo lo que no da una imagen
       suelta. */
    function moverCursor(segundos) {
      if (!duracion) return;
      cursor.style.left = Math.max(0, Math.min(100, segundos / duracion * 100)) + '%';
    }

    /* Click en el espectrograma -> saltar a ese instante del audio. */
    canvas.addEventListener('click', (ev) => {
      if (!duracion || !cfg.onBuscar) return;
      const caja = canvas.getBoundingClientRect();
      cfg.onBuscar((ev.clientX - caja.left) / caja.width * duracion);
    });

    return { mostrar, ocultar, limpiar, moverCursor,
             get visible() { return !panel.hidden; },
             get modo() { return modo; } };
  }

  return { crear };
})();
