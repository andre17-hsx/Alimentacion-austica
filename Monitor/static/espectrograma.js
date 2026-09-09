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
 * Esto NO es lo que ve el modelo: es un espectrograma lineal en dB pensado para
 * el ojo humano, con el eje de frecuencia logaritmico. Para la representacion
 * exacta del modelo (mel de 128 bandas) esta /api/espectrograma.
 */
'use strict';

window.Monitor = window.Monitor || {};
window.Monitor.Espectrograma = (function () {

  // Tamano de la ventana de analisis. 2048 muestras a 44.1 kHz son 46 ms y
  // ~21.5 Hz de resolucion. Es el compromiso tiempo/frecuencia: subirlo afina
  // las bandas pero emborrona los chasquidos, que son transitorios de pocos
  // milisegundos; bajarlo hace lo contrario.
  //
  // Se subio de 1024 a 2048 porque a 43 Hz por bin la zona baja del eje
  // logaritmico salia en bandas gruesas y borrosas.
  const N_FFT = 2048;

  /* --- contraste ---
   *
   * El negro se ancla al PISO DE RUIDO del propio clip, no al pico.
   *
   * Con un rango fijo bajo el pico (lo que habia antes: pico-70 dB), una
   * grabacion real salia como una manta morada uniforme: el ruido de fondo del
   * hidrofono caia en mitad del rango, ocupaba casi toda la imagen y se comia
   * los chasquidos, que es justo lo que se viene a ver. En un tono sintetico no
   * se notaba, porque ahi el "fondo" es silencio digital y no ruido real.
   */
  // Punto de negro: percentil del residuo que queda tras aplanar el piso de
  // ruido. Por encima del 50 % a proposito, para que el moteado del ruido de
  // fondo -- que ocupa casi toda la imagen -- caiga del lado oscuro.
  const PERCENTIL_NEGRO = 0.78;

  // Ancho del contraste en dB por encima de ese punto. Es FIJO y no otro
  // percentil: tras el aplanado la escala ya esta normalizada, asi que un
  // ancho fijo hace que dos clips distintos se vean con el mismo criterio y se
  // puedan comparar de un vistazo. Con un percentil, cada clip se estiraba a su
  // propio rango y uno tranquilo salia tan "lleno" como uno con actividad.
  //
  // 14 dB es lo que separa el ruido de fondo de un chasquido: mas ancho y los
  // chasquidos salen apagados, mas estrecho y el propio ruido satura.
  const RANGO_DB = 14;

  // Banda que se muestra.
  //
  // El tope coincide con MEL_FMAX_HZ de ../Modelo/config.py y con el Nyquist
  // real de estas grabaciones (44.1 kHz / 2 = 22050).
  //
  // El piso NO coincide con MEL_FMIN_HZ (50 Hz): esta vista es para el ojo, no
  // para el modelo. En escala logaritmica el tramo 50-500 Hz se lleva casi un
  // tercio de la altura para mostrar la zona donde la FFT tiene MENOS
  // resolucion, asi que se veia como una mancha gruesa que aplastaba todo lo
  // demas. Cortando en 500 Hz, la banda util ocupa la imagen entera.
  const F_MIN = 500;
  const F_MAX = 20000;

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
    const salto = Math.max(1, Math.floor((n - N_FFT) / columnas));
    const bins = N_FFT / 2;
    const ventana = hann(N_FFT);
    const magnitudes = new Float32Array(columnas * bins);
    const re = new Float32Array(N_FFT), im = new Float32Array(N_FFT);

    for (let col = 0; col < columnas; col++) {
      const inicio = col * salto;
      for (let i = 0; i < N_FFT; i++) {
        const m = inicio + i;
        re[i] = m < n ? señal[m] * ventana[i] : 0;
        im[i] = 0;
      }
      fft(re, im);
      for (let k = 0; k < bins; k++) {
        const p = re[k] * re[k] + im[k] * im[k];
        // +1e-12 para que el log de un bin exactamente en cero no de -Infinity
        // y contamine el maximo y la normalizacion.
        magnitudes[col * bins + k] = 10 * Math.log10(p + 1e-12);
      }
    }

    aplanarRuido(magnitudes, columnas, bins);
    const { piso, techo } = limites(magnitudes);
    return { magnitudes, columnas, bins, piso, techo, sr: buffer.sampleRate,
             duracion: buffer.duration };
  }

  /* --- aplanado del piso de ruido ---
   *
   * A cada banda de frecuencia se le resta su propio nivel de fondo, en vez de
   * usar un unico punto de negro para toda la imagen.
   *
   * Por que hace falta: en estas grabaciones el piso de ruido NO esta al mismo
   * nivel en todas las frecuencias -- hay mucha mas energia en los graves. Con
   * un solo umbral global, o los graves salen encendidos (la manta morada) o
   * los agudos salen en negro y se pierde lo que pasa ahi.
   *
   * El detalle que importa: el perfil se SUAVIZA en frecuencia antes de
   * restarlo. Restando el perfil crudo, un tono continuo como el del aireador
   * se borraria a si mismo, porque el es su propio nivel de fondo en esa
   * banda. Suavizado sobre una ventana ancha, la pendiente del ruido -- que es
   * ancha -- se va, y un pico estrecho sobrevive.
   *
   * Se usa la MEDIANA y no la media porque los chasquidos son picos raros y
   * muy fuertes: la media los absorberia y subiria el fondo justo donde hay
   * senal, que es lo contrario de lo que se busca.
   */
  const SUAVIZADO_BINS = 41;   // ancho del suavizado del perfil, en bins

  function aplanarRuido(magnitudes, columnas, bins) {
    const perfil = new Float32Array(bins);
    const paso = Math.max(1, Math.floor(columnas / 240));   // basta una muestra
    const cuantas = Math.ceil(columnas / paso);
    const col = new Float32Array(cuantas);

    for (let k = 0; k < bins; k++) {
      for (let c = 0, j = 0; c < columnas; c += paso, j++) col[j] = magnitudes[c * bins + k];
      const orden = col.slice().sort();
      perfil[k] = orden[orden.length >> 1];
    }

    // Media movil sobre el perfil. Se acumula la suma para que el coste no
    // dependa del ancho de la ventana.
    const suave = new Float32Array(bins);
    const mitad = SUAVIZADO_BINS >> 1;
    let suma = 0;
    for (let k = 0; k < Math.min(mitad, bins); k++) suma += perfil[k];
    for (let k = 0, dentro = Math.min(mitad, bins); k < bins; k++) {
      const entra = k + mitad, sale = k - mitad - 1;
      if (entra < bins) { suma += perfil[entra]; dentro++; }
      if (sale >= 0) { suma -= perfil[sale]; dentro--; }
      suave[k] = suma / dentro;
    }

    for (let c = 0; c < columnas; c++) {
      const base = c * bins;
      for (let k = 0; k < bins; k++) magnitudes[base + k] -= suave[k];
    }
  }

  /* Percentiles de la matriz, sobre una muestra. Ordenar los ~740k valores
     completos no aporta precision util para elegir un punto de negro, y si
     cuesta bastante mas; con uno de cada 7 el percentil no se mueve. */
  function limites(magnitudes) {
    const paso = 7;
    const muestra = new Float32Array(Math.ceil(magnitudes.length / paso));
    for (let i = 0, j = 0; i < magnitudes.length; i += paso, j++) muestra[j] = magnitudes[i];
    muestra.sort();

    const piso = muestra[Math.min(muestra.length - 1,
                         Math.floor(PERCENTIL_NEGRO * (muestra.length - 1)))];
    return { piso, techo: piso + RANGO_DB };
  }

  /* --- color ---
     Aproximacion de la paleta "magma": negro -> morado -> naranja -> claro.
     Se usa una secuencial y perceptualmente ordenada a proposito: con un
     arcoiris, saltos de color que no corresponden a saltos de energia hacen
     ver bandas donde no las hay. */
  const PALETA = [
    [0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99],
    [212, 72, 66], [245, 125, 21], [252, 194, 71], [252, 253, 191],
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
    const logMin = Math.log(F_MIN), logMax = Math.log(Math.min(F_MAX, nyquist));

    // El eje de frecuencia es LOGARITMICO. En lineal, la banda del aireador y
    // los chasquidos -- que viven en los primeros kHz -- quedarian aplastados
    // en la franja de abajo y los 15 kHz vacios ocuparian media imagen.
    //
    // Cada fila de pixeles cubre un RANGO de bins, y arriba del eje ese rango
    // es ancho (cerca de 20 kHz, una fila abarca varios cientos de Hz). Antes
    // se tomaba solo el bin mas cercano y se tiraba el resto: un tono que
    // cayera en un bin no muestreado desaparecia, y al mover una fila
    // reaparecia -- lineas que parpadean y se cortan sin motivo. Ahora se toma
    // el MAXIMO del rango, que es lo que conserva visible un tono estrecho.
    const hzDeFila = y => Math.exp(logMin + (logMax - logMin) * (1 - y / (alto - 1)));
    const binDeHz = hz => Math.max(0, Math.min(datos.bins - 1,
                                   Math.round(hz / nyquist * datos.bins)));

    for (let y = 0; y < alto; y++) {
      // y=0 es arriba y ahi va la frecuencia MAS ALTA, como en cualquier
      // espectrograma. Los limites del rango son los puntos medios hacia las
      // filas vecinas, para que las franjas se toquen sin solaparse.
      const hzArriba = hzDeFila(Math.max(0, y - 0.5));
      const hzAbajo = hzDeFila(Math.min(alto - 1, y + 0.5));
      const desde = binDeHz(hzAbajo);
      const hasta = Math.max(desde, binDeHz(hzArriba));

      for (let x = 0; x < ancho; x++) {
        const base = x * datos.bins;
        let db = -Infinity;
        for (let k = desde; k <= hasta; k++) {
          const v = datos.magnitudes[base + k];
          if (v > db) db = v;
        }
        const [r, g, b] = color((db - datos.piso) / (datos.techo - datos.piso));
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
    return [500, 1000, 2000, 5000, 10000, 20000]
      .filter(hz => hz >= F_MIN && hz <= F_MAX)
      .map(hz => {
        const logMin = Math.log(F_MIN), logMax = Math.log(F_MAX);
        const frac = (Math.log(hz) - logMin) / (logMax - logMin);
        return { hz, texto: hz >= 1000 ? (hz / 1000) + 'k' : String(hz),
                 arribaPct: (1 - frac) * 100 };
      });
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
