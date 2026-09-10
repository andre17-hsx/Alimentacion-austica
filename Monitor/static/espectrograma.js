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

  /* --- calculo ---
     Devuelve una matriz de magnitudes en dB: `columnas` instantes por
     N_FFT/2 bins de frecuencia. */
  function calcular(buffer, columnas) {
    // Mono: los hidrofonos son de un canal, pero si llegara un wav estereo se
    // promedian en vez de descartar un canal en silencio.
    const canales = buffer.numberOfChannels;
    const n = buffer.length;
    const señal = new Float32Array(n);
    for (let c = 0; c < canales; c++) {
      const datos = buffer.getChannelData(c);
      for (let i = 0; i < n; i++) señal[i] += datos[i] / canales;
    }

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

    return { magnitudes, columnas, bins, sr: buffer.sampleRate,
             duracion: buffer.duration };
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

  /* --- etiquetas del eje ---
     Van en un elemento aparte y no dibujadas dentro del canvas: el canvas se
     estira por CSS para ocupar el ancho disponible, y un texto pintado dentro
     se estiraria con el. */
  function etiquetasHz() {
    // Las marcas se colocan segun su posicion en MEL, no en Hz: en este eje
    // 10 kHz no cae a media altura sino bastante mas arriba.
    const melMin = aMel(F_MIN), melMax = aMel(F_MAX);
    return [100, 500, 1000, 2000, 5000, 10000, 20000]
      .filter(hz => hz >= F_MIN && hz <= F_MAX)
      .map(hz => ({
        hz,
        texto: hz >= 1000 ? (hz / 1000) + 'k' : String(hz),
        arribaPct: (1 - (aMel(hz) - melMin) / (melMax - melMin)) * 100,
      }));
  }

  /* --- API ---
   *
   * `crear` devuelve un objeto con mostrar(id)/ocultar(). Decodifica el wav de
   * /api/audio, que es el mismo que ya suena en el reproductor: se pide por id
   * de fila, nunca por ruta.
   */
  function crear(opciones) {
    const cfg = opciones || {};
    const panel = document.getElementById('espectro-panel');
    const canvas = document.getElementById('espectro-canvas');
    const estado = document.getElementById('espectro-estado');
    const ejeY = document.getElementById('espectro-eje');
    const cursor = document.getElementById('espectro-cursor');
    if (!panel || !canvas) return null;

    let ctxAudio = null;
    let idActual = null;
    let peticion = 0;      // descarta respuestas de clips ya abandonados
    let duracion = 0;

    ejeY.innerHTML = etiquetasHz()
      .map(e => `<span style="top:${e.arribaPct.toFixed(1)}%">${e.texto}</span>`)
      .join('');

    async function mostrar(id, texto) {
      panel.hidden = false;

      // Panel abierto sin clip: se puede dejar fijo desde el primer momento y
      // que cada clip que se reproduzca se pinte solo, sin volver a pulsar.
      if (id === null || id === undefined) {
        peticion++;
        idActual = null;
        estado.hidden = false;
        estado.textContent = 'Pulsa ▶ en una fila para ver su espectrograma';
        return;
      }

      if (id === idActual) return;      // ya esta pintado
      idActual = id;
      const mio = ++peticion;

      cursor.style.left = '0%';
      estado.hidden = false;
      estado.textContent = 'Calculando espectrograma' + (texto ? ' de ' + texto : '') + '...';

      try {
        // decodeAudioData funciona con el contexto suspendido, asi que esto no
        // necesita un gesto del usuario ni interfiere con la cadena de
        // reproduccion (que cuelga de su propio AudioContext).
        if (!ctxAudio) {
          const AC = window.AudioContext || window.webkitAudioContext;
          if (!AC) throw new Error('este navegador no tiene Web Audio');
          ctxAudio = new AC();
        }
        const resp = await fetch('/api/audio?id=' + encodeURIComponent(id));
        if (!resp.ok) throw new Error('no se pudo descargar el clip');
        const bruto = await resp.arrayBuffer();

        // Se entregan los bytes ANTES de decodificar, y por dos razones. Una:
        // decodeAudioData DESACOPLA el ArrayBuffer que recibe, asi que despues
        // ya no sirve para nada. Dos: quien escucha esto puede darselos al
        // <audio> y ahorrarse una segunda descarga del mismo clip -- medido,
        // son 2.5 MB por clip de 30 s que el navegador no reutiliza solo.
        if (mio === peticion && cfg.onBytes) cfg.onBytes(id, bruto);

        const buffer = await ctxAudio.decodeAudioData(bruto);
        if (mio !== peticion) return;   // el usuario ya cambio de clip

        const columnas = Math.max(400, Math.min(1600, panel.clientWidth || 900));
        const datos = calcular(buffer, columnas);
        if (mio !== peticion) return;
        duracion = datos.duracion;
        pintar(canvas, datos);
        estado.hidden = true;
      } catch (e) {
        if (mio !== peticion) return;
        idActual = null;
        estado.hidden = false;
        estado.textContent = 'No se pudo dibujar el espectrograma: ' + e.message;
      }
    }

    function ocultar() {
      panel.hidden = true;
    }

    function limpiar() {
      idActual = null;
      peticion++;
      duracion = 0;
      cursor.style.left = '0%';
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
             get visible() { return !panel.hidden; } };
  }

  return { crear };
})();
