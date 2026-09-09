/* Piezas compartidas por el dashboard y la pantalla de comparacion.
 *
 * Antes estaban duplicadas linea por linea en las dos plantillas: la cadena de
 * Web Audio, el selector de ganancia, la paginacion entera, el escapado de
 * HTML y el calculo del intervalo del clip. Eran ~250 lineas por duplicado, y
 * ya habian divergido -- /comparacion escapaba el HTML y el dashboard no.
 *
 * No hay build step ni framework a proposito: es un <script src> normal que se
 * carga ANTES del script en linea de cada pagina y deja un unico objeto global
 * `Monitor`. El markup que acompana a estas piezas vive en los parciales
 * templates/_reproductor.html y templates/_paginacion.html, para que tampoco
 * el HTML se duplique.
 */
'use strict';

/* Se FUSIONA sobre lo que ya haya en `Monitor` en vez de asignar el objeto
   entero. Asignando, este archivo borraba lo que hubiera registrado antes otro
   script -- que es justo lo que pasaba con espectrograma.js: se cargaba
   primero, dejaba Monitor.Espectrograma, y esta linea lo tiraba a la basura.
   El sintoma era mudo: el boton del espectrograma no hacia nada y la consola
   no decia una palabra. Asi el orden de los <script> deja de importar. */
window.Monitor = Object.assign(window.Monitor || {}, (function () {

  /* --- escapado ---
     Los nombres de archivo y las rutas salen del disco, no de un formulario,
     asi que hoy no pueden traer comillas (Windows no las admite en un nombre).
     Se escapan igual: es una linea, y el dia que la fuente sea manipulable no
     habra que acordarse de nada. */
  function escapar(s) {
    return String(s).replace(/[&<>"']/g, c => (
      { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  /* --- intervalo del clip ---
     "38test_06_06_2026 09_28_32 - 09_29_02.wav" -> "09:28:32 – 09:29:02".

     Las tablas muestran esto en vez del nombre del archivo: el nombre es largo,
     no aporta nada que no este ya en la fila y obligaba a truncarlo con puntos
     suspensivos en cuanto la pantalla se estrechaba.

     El regex exige el ANIO delante para no confundirse con la fecha, que usa
     los mismos separadores: sin el, "06_06_2026" podria colar como una hora. */
  const RANGO_REGEX =
    /\d{4}[ _\-]+(\d{2})[_\-](\d{2})[_\-](\d{2})\s*-\s*(\d{2})[_\-](\d{2})[_\-](\d{2})/;

  function crearIntervalo(duracionClipS) {
    const dd = n => String(n).padStart(2, '0');
    return function intervalo(f) {
      // Se prefiere el fin que trae el propio nombre: es la hora real de corte.
      // Solo si el nombre no sigue la convencion se estima con la duracion
      // nominal, que puede no valer para el ultimo clip de una sesion.
      const m = RANGO_REGEX.exec(f.archivo || '');
      if (m) return `${m[1]}:${m[2]}:${m[3]} – ${m[4]}:${m[5]}:${m[6]}`;
      const p = /^(\d{2}):(\d{2}):(\d{2})$/.exec(f.hora || '');
      if (!p) return f.hora || '';
      const fin = new Date(0);
      fin.setHours(+p[1], +p[2], +p[3] + duracionClipS);
      return `${f.hora} – ${dd(fin.getHours())}:${dd(fin.getMinutes())}:${dd(fin.getSeconds())}`;
    };
  }

  /* --- reproductor con amplificacion ---
   *
   * Los hidrofonos graban muy bajo y el control de volumen del <audio> solo
   * ATENUA: su maximo es el 100 % de lo que trae el archivo. Para subir por
   * encima hay que meter la senal por Web Audio y multiplicarla.
   *
   *   audio -> ganancia -> limitador -> altavoces
   *
   * El limitador esta porque multiplicar por 16 o 32 saca los picos fuera de
   * rango, y un pico recortado a lo bruto suena a chasquido roto -- justo el
   * tipo de sonido que aqui se intenta identificar. Actua solo en los picos
   * (umbral -3 dB), asi que el resto del clip se oye tal cual.
   */
  const GANANCIA_POR_DEFECTO = 4;
  const CLAVE_GANANCIA = 'monitor_ganancia';
  const CLAVE_ESPECTRO = 'monitor_espectrograma';
  const TEXTO_VACIO = 'Selecciona una fila para cargar el clip aqui';

  function crearReproductor(opciones) {
    const cfg = opciones || {};
    const audio = document.getElementById('audio');
    const etiqueta = document.getElementById('rep-archivo');
    const selGanancia = document.getElementById('ganancia');
    const cerrar = document.getElementById('rep-cerrar');
    const botonEspectro = document.getElementById('espectro-toggle');

    let ctx = null, nodoGanancia = null;
    let idActual = null, textoActual = '';

    let urlBlob = null;

    /* Los bytes que el espectrograma ya descargo se le pasan al <audio> como
       Blob, para que pulsar play NO vuelva a bajar el mismo clip del servidor.
       Medido: sin esto son dos descargas de 2.5 MB por clip de 30 s.

       Solo se hace con el audio parado y sin empezar: cambiar el src de un
       clip que ya esta sonando lo cortaria de golpe. Como poner el src no
       descarga nada (preload="none"), esto llega a tiempo en el caso normal --
       seleccionar la fila y pulsar play despues -- sin retrasar el arranque. */
    function usarBytesDescargados(id, bytes) {
      if (id !== idActual || !audio.paused || audio.currentTime > 0) return;
      // El Blob copia los bytes aqui mismo, antes de que decodeAudioData
      // desacople el ArrayBuffer original.
      const url = URL.createObjectURL(new Blob([bytes], { type: 'audio/wav' }));
      soltarBlob();
      urlBlob = url;
      audio.src = url;
    }

    // Sin revocar, cada clip revisado deja su copia en memoria del navegador.
    function soltarBlob() {
      if (urlBlob) URL.revokeObjectURL(urlBlob);
      urlBlob = null;
    }

    /* Espectrograma (static/espectrograma.js). Es opcional a proposito: si ese
       script no esta cargado, el reproductor funciona igual que siempre. */
    const espectro = (window.Monitor && window.Monitor.Espectrograma)
      ? window.Monitor.Espectrograma.crear({
          // Click en el espectrograma -> saltar a ese instante.
          onBuscar(segundos) { audio.currentTime = segundos; },
          onBytes: usarBytesDescargados,
        })
      : null;

    function gananciaGuardada() {
      const v = parseFloat(localStorage.getItem(CLAVE_GANANCIA));
      return Number.isFinite(v) && v > 0 ? v : GANANCIA_POR_DEFECTO;
    }

    /* Ganancia actual, siempre un numero valido.

       El <select> RECHAZA un valor que no este entre sus opciones y se queda
       vacio: pasa si en localStorage hay una ganancia de una version anterior
       con otra lista de opciones. Sin este filtro, parseFloat("") da NaN,
       asignarlo a gain.value lanza y la cadena de audio queda a medio montar,
       con el clip sonando mudo y sin ninguna pista de por que. */
    function gananciaActual() {
      const v = parseFloat(selGanancia.value);
      return Number.isFinite(v) && v > 0 ? v : GANANCIA_POR_DEFECTO;
    }

    function construirCadena() {
      // createMediaElementSource solo puede llamarse UNA vez por elemento, de
      // ahi que la cadena se monte una sola vez y se reutilice.
      if (ctx) return;
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;   // navegador sin Web Audio: se oye al volumen original
      ctx = new AC();
      const fuente = ctx.createMediaElementSource(audio);
      nodoGanancia = ctx.createGain();
      nodoGanancia.gain.value = gananciaActual();

      const limitador = ctx.createDynamicsCompressor();
      limitador.threshold.value = -3;
      limitador.knee.value = 0;
      limitador.ratio.value = 20;
      limitador.attack.value = 0.002;
      limitador.release.value = 0.1;

      fuente.connect(nodoGanancia);
      nodoGanancia.connect(limitador);
      limitador.connect(ctx.destination);
    }

    selGanancia.value = String(gananciaGuardada());
    // Si el valor guardado ya no es una de las opciones, el <select> lo dejo
    // vacio: se vuelve al de por defecto para que la lista muestre lo que de
    // verdad se va a aplicar.
    if (!selGanancia.value) selGanancia.value = String(GANANCIA_POR_DEFECTO);

    selGanancia.addEventListener('change', () => {
      const v = gananciaActual();
      localStorage.setItem(CLAVE_GANANCIA, v);
      if (nodoGanancia) nodoGanancia.gain.value = v;   // aplica en caliente
    });

    audio.addEventListener('error', () => {
      etiqueta.textContent = 'no se pudo cargar el audio (revisa que el archivo siga en disco)';
    });

    /* Un clip se puede cargar sin sonar (seleccionar una fila) y arrancarse
       despues con el boton play del PROPIO reproductor, que es del navegador y
       no pasa por `cargar`. Sin esto, esos audios sonarian sin la cadena de
       ganancia montada -- o sea al volumen original del archivo, que con estos
       hidrofonos es casi inaudible -- y el selector de x1..x32 no haria nada.
       El evento 'play' es tambien un gesto del usuario, asi que el navegador
       deja crear el AudioContext aqui. */
    audio.addEventListener('play', () => {
      construirCadena();
      if (ctx && ctx.state === 'suspended') ctx.resume();
    });

    function vaciar() {
      audio.pause();
      audio.removeAttribute('src');
      audio.load();                 // corta la descarga en curso
      soltarBlob();
      etiqueta.textContent = TEXTO_VACIO;
      etiqueta.classList.add('rep-vacio');
      idActual = null;
      textoActual = '';
      if (espectro) espectro.limpiar();
      if (cfg.onVaciar) cfg.onVaciar();
    }

    /* --- espectrograma ---
       El boton recuerda su estado: quien revisa audios mirando la forma de la
       senal lo quiere abierto para toda la sesion, no una vez por clip. */
    if (espectro && botonEspectro) {
      const sincronizarBoton = () => {
        botonEspectro.classList.toggle('activo', espectro.visible);
        botonEspectro.setAttribute('aria-pressed', String(espectro.visible));
      };

      botonEspectro.addEventListener('click', () => {
        if (espectro.visible) {
          espectro.ocultar();
          localStorage.setItem(CLAVE_ESPECTRO, '0');
        } else {
          localStorage.setItem(CLAVE_ESPECTRO, '1');
          // Sin clip cargado se abre vacio: asi el estado del boton no depende
          // de si ya pulsaste play, y el siguiente clip se pinta solo.
          if (idActual) espectro.mostrar(idActual, textoActual);
          else espectro.mostrar(null, '');
        }
        sincronizarBoton();
      });

      if (localStorage.getItem(CLAVE_ESPECTRO) === '1') {
        espectro.mostrar(null, '');
        sincronizarBoton();
      }

      // El cabezal solo se mueve mientras el panel esta a la vista: recalcular
      // un estilo cuatro veces por segundo contra un panel oculto es trabajo
      // tirado.
      audio.addEventListener('timeupdate', () => {
        if (espectro.visible) espectro.moverCursor(audio.currentTime);
      });
    }

    // Vacia, pero NO oculta: la barra es fija y desaparecerla dejaria un hueco
    // que salta cada vez que se pulsa.
    cerrar.addEventListener('click', vaciar);

    return {
      /* `id` es el de la fila en `detecciones`. Se pide por id y nunca por
         ruta: /api/audio solo acepta ids de filas que el propio sistema
         escribio, asi el navegador no puede nombrar un archivo del servidor. */
      /* `opciones.reproducir: false` deja el clip CARGADO y listo, pero sin
         sonar: es lo que quiere quien va seleccionando filas para mirar su
         espectrograma, y solo pulsa play en las que le interesan. Arrancar el
         audio en cada seleccion obligaba a pausarlo una y otra vez. */
      cargar(id, texto, opciones) {
        const auto = !(opciones && opciones.reproducir === false);
        etiqueta.textContent = texto || '';
        etiqueta.classList.remove('rep-vacio');
        idActual = id;
        textoActual = texto || '';
        // El blob del clip anterior ya no sirve: liberarlo aqui evita acumular
        // una copia de 2.5 MB por cada clip revisado.
        soltarBlob();
        // Solo si el panel esta abierto: calcular la FFT de un clip que nadie
        // esta mirando congelaria la pagina por nada en cada seleccion.
        if (espectro && espectro.visible) espectro.mostrar(id, textoActual);
        audio.src = '/api/audio?id=' + encodeURIComponent(id);
        if (!auto) return;

        // La cadena se monta aqui y no al cargar la pagina: los navegadores
        // solo dejan crear un AudioContext a partir de un gesto del usuario.
        construirCadena();
        if (ctx && ctx.state === 'suspended') ctx.resume();
        audio.play().catch(() => {
          etiqueta.textContent = 'no se pudo reproducir este audio';
        });
      },
      vaciar,
    };
  }

  /* --- paginacion ---
   *
   * Los cinco botones y los dos indicadores son identicos en las dos
   * pantallas. Lo unico propio de cada una es que hacer al cambiar de pagina,
   * que llega como `onIr`.
   *
   * El total de paginas se recuerda de la ultima respuesta para poder acotar:
   * pulsar "siguiente" en la ultima pagina no debe pedir una que no existe.
   */
  function crearPaginacion(opciones) {
    const el = {
      rango: document.getElementById('rango'),
      indicador: document.getElementById('indicador'),
      primera: document.getElementById('primera'),
      anterior: document.getElementById('anterior'),
      siguiente: document.getElementById('siguiente'),
      ultima: document.getElementById('ultima'),
    };
    let pagina = 1, totalPaginas = 1;

    function irA(n) {
      opciones.onIr(Math.min(Math.max(1, n), totalPaginas));
    }
    el.primera.addEventListener('click', () => irA(1));
    el.anterior.addEventListener('click', () => irA(pagina - 1));
    el.siguiente.addEventListener('click', () => irA(pagina + 1));
    el.ultima.addEventListener('click', () => irA(totalPaginas));

    return {
      /* `d` es la respuesta del endpoint tal cual: los dos usan los mismos
         nombres de campo, que es lo que permite compartir esto. */
      pintar(d) {
        pagina = d.pagina;
        totalPaginas = d.total_paginas;
        el.rango.textContent = d.total
          ? `${d.desde_fila}–${d.hasta_fila} de ${d.total}`
          : 'sin resultados';
        el.indicador.textContent = `Pagina ${d.pagina} de ${d.total_paginas}`;
        const enPrimera = d.pagina <= 1, enUltima = d.pagina >= d.total_paginas;
        el.primera.disabled = enPrimera;
        el.anterior.disabled = enPrimera;
        el.siguiente.disabled = enUltima;
        el.ultima.disabled = enUltima;
      },
    };
  }

  return { escapar, crearIntervalo, crearReproductor, crearPaginacion };
})());
