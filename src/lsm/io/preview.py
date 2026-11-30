"""Dibujo del preview de captura. Capa de visualización, nada más.

Aquí vive lo único que se espeja en todo el proyecto. El detector recibe siempre
el cuadro tal como sale de la cámara (`feature-spec.md` §0.3); lo que se ve en
pantalla va reflejado porque es lo que espera quien se mira, y el reflejo se
aplica al final, sobre píxeles que ya no van a ningún sitio.

La geometría del espejado no está aquí sino en `lsm.capture.preview_position`, que
es código puro y por tanto testeable sin OpenCV. Este módulo solo pinta.

Se dibujan las conexiones a mano en vez de usar las utilidades de MediaPipe: desde
MediaPipe 1.0 el paquete `solutions` —donde vivía `drawing_utils`— ya no se
distribuye, y de todos modos la topología de la mano es estructura del proyecto y
está en `lsm.types.HAND_CONNECTIONS`, no una cortesía de la librería.

Importa `cv2` de forma diferida, como el resto de `io/`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from lsm.capture import WindowQuality, explain, preview_position
from lsm.segmentation import State
from lsm.telemetry import render_fps, tasa_insuficiente
from lsm.types import HAND_CONNECTIONS, Handedness, Prediction, RawFrame, SampleKind

#: Colores BGR, que es el orden de OpenCV.
_VERDE = (120, 220, 120)
_ROJO = (90, 90, 240)
_AMBAR = (60, 190, 250)
_BLANCO = (245, 245, 245)
_GRIS = (150, 150, 150)
_NEGRO = (20, 20, 20)

_FUENTE = 0  # cv2.FONT_HERSHEY_SIMPLEX, sin importar cv2 para una constante.


@dataclass(frozen=True, slots=True)
class HudState:
    """Todo lo que el preview tiene que decir en un instante dado.

    Es un dato y no un puñado de argumentos sueltos para que el CLI pueda armarlo
    y pasarlo entero, y para que se vea de un vistazo qué información necesita
    quien graba: qué letra toca, cuántas lleva, si la ventana serviría ahora
    mismo, y con qué mano cree el detector que está firmando.
    """

    #: Letra objetivo, tal como se escribe para una persona: `Ñ`, `LL`, `RR`.
    letra: str
    #: Etiqueta interna, la que va al nombre de archivo.
    label: str
    kind: SampleKind
    guardadas: int
    objetivo: int
    quality: WindowQuality
    max_dispersion: float
    min_trajectory_arc: float
    #: Frames grabados hasta ahora, si hay una grabación dinámica en curso.
    grabando: int | None
    #: Último mensaje que mostrar, ya sea de éxito o de rechazo.
    mensaje: str
    guarda_video: bool
    #: MediaPipe lleva un rato contradiciendo a la mano declarada con la mano
    #: quieta (`lsm.hand_check`). Solo se pregunta; la mano no cambia sola.
    aviso_mano: bool = False


@dataclass(frozen=True, slots=True)
class DemoHudState:
    """Todo lo que la demo tiene que decir en un instante.

    `HudState` es de captura —letra objetivo, muestras guardadas, si graba
    video— y no sirve aquí. Lo que la demo necesita enseñar es otra cosa: qué
    lleva escrito y por qué la máquina de estados está donde está.
    """

    #: El texto completo, palabras cerradas incluidas.
    texto: str
    #: La palabra en curso, para verla crecer letra a letra.
    palabra: str
    estado: State
    #: Última predicción, aunque se haya rechazado. `None` antes de la primera.
    ultima: Prediction | None
    #: σ de la ventana actual, si la hay.
    dispersion: float | None
    #: Último mensaje: por qué se rechazó, o qué se acaba de borrar.
    mensaje: str
    #: Tasa de cuadros del bucle y de la tubería, promediadas sobre los últimos
    #: `telemetry.fps_window_frames` cuadros. `None` mientras no haya medida: el
    #: primer cuadro se dibuja antes de que su segmentación haya corrido, y
    #: `--desde-dataset` no mide nada porque no hay bucle en vivo que medir.
    #:
    #: Van en el HUD porque la tasa es la unidad en la que están expresados
    #: todos los umbrales de la segmentación: sin verla, "tarda en confirmar" no
    #: se puede separar de "la tubería va a 9 fps".
    fps_entrega: float | None = None
    fps_procesamiento: float | None = None
    #: Tasa por debajo de la cual el HUD avisa (`telemetry.min_fps`). Viaja en el
    #: dato en vez de leerlo el dibujo: este módulo pinta, y quién decide qué
    #: enseñar es el CLI.
    fps_minimo: float | None = None
    #: Lo que pide la sesión guiada de diagnóstico (`lsm-demo diagnosticar`).
    #: Vacío en una sesión normal. Cuando lo hay, ocupa la línea de avisos: es
    #: lo único que quien firma tiene que leer durante el diagnóstico.
    instruccion: str = ""
    #: Ver `HudState.aviso_mano`.
    aviso_mano: bool = False
    #: La mano declarada ahora. Cambia con la tecla `m` (ADR 0037). `None` en
    #: `--desde-dataset`, donde no hay sesión en vivo.
    mano: Handedness | None = None


def draw_landmarks(
    image: Any, frame: RawFrame, *, mirrored: bool, ghost: bool = False
) -> None:
    """Dibuja el esqueleto de la mano sobre la imagen, en su sitio.

    Modifica `image` en el lugar: es un arreglo de OpenCV de varios megabytes por
    cuadro y copiarlo treinta veces por segundo para no mutar nada sería una
    elegancia cara.

    `ghost` lo dibuja en gris y fino: es el esqueleto crudo debajo del filtrado,
    para comparar a ojo cuánto temblor quita el One Euro (`lsm-demo
    --comparar-one-euro`).
    """
    import cv2

    height, width = int(image.shape[0]), int(image.shape[1])
    puntos = [
        preview_position(landmark, width, height, mirrored=mirrored)
        for landmark in frame.landmarks
    ]

    linea, grosor, radio = (_GRIS, 1, 2) if ghost else (_VERDE, 2, 3)
    for inicio, fin in HAND_CONNECTIONS:
        cv2.line(image, puntos[inicio], puntos[fin], linea, grosor, cv2.LINE_AA)
    for punto in puntos:
        cv2.circle(image, punto, radio, _GRIS if ghost else _BLANCO, -1, cv2.LINE_AA)


def draw_hud(image: Any, state: HudState) -> None:
    """Dibuja la información de la sesión sobre el cuadro.

    Lo que se muestra sale directamente de `ARQUITECTURA.md` §4.7 —letra objetivo,
    contador de muestras, preview con landmarks— más el indicador de dispersión σ
    del `feature-spec.md` §2, que es lo que convierte la sesión en algo medible:
    sin él, quien graba se entera de que las veinte repeticiones salieron
    temblorosas cuando ya se fue a su casa.
    """
    import cv2

    height, width = int(image.shape[0]), int(image.shape[1])
    _panel(image, 0, 0, width, 96)

    cv2.putText(
        image,
        f"{state.letra}",
        (18, 68),
        _FUENTE,
        2.0,
        _BLANCO,
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        f"{state.label}  [{state.kind.value.lower()}]",
        (110, 40),
        _FUENTE,
        0.6,
        _GRIS,
        1,
        cv2.LINE_AA,
    )

    completo = state.guardadas >= state.objetivo
    cv2.putText(
        image,
        f"{state.guardadas}/{state.objetivo}",
        (110, 72),
        _FUENTE,
        0.8,
        _VERDE if completo else _BLANCO,
        2,
        cv2.LINE_AA,
    )

    lateralidad = state.quality.handedness
    cv2.putText(
        image,
        _texto_lateralidad(lateralidad),
        (width - 260, 40),
        _FUENTE,
        0.6,
        _BLANCO if lateralidad is not None else _GRIS,
        1,
        cv2.LINE_AA,
    )
    if state.guarda_video:
        cv2.putText(
            image,
            "REC video (con consentimiento)",
            (width - 260, 68),
            _FUENTE,
            0.5,
            _ROJO,
            1,
            cv2.LINE_AA,
        )

    _draw_calidad(image, state, origen=(width - 260, 84))
    _draw_estado(image, state, alto=height, ancho=width)
    if state.aviso_mano:
        draw_hand_warning(image)


def _draw_calidad(image: Any, state: HudState, origen: tuple[int, int]) -> None:
    """La barra que hay que mirar mientras se firma. Cuál es, depende del modo.

    Los dos modos tienen un criterio gradual y son opuestos, así que la barra mide
    cosas distintas según lo que se esté grabando:

    - **Estática**: σ contra `quality.max_dispersion`. Verde mientras la mano esté
      quieta, roja si se movió de más.
    - **Dinámica**: longitud de arco de τ contra `capture.min_trajectory_arc`.
      Verde cuando el trazo ya recorrió lo suficiente, roja mientras no. Aquí la
      barra **se llena hacia el aprobado**, al revés que la de σ.

    Sin la segunda barra, una J en la que la mano apenas se movió se guardaba sin
    que nadie lo notara y quedaba en el dataset como una I con otra etiqueta. Quien
    graba tiene que saber **antes** de pulsar la tecla si la muestra sirve; después
    ya no hay forma de mirar el archivo y saberlo.

    En los dos casos la barra llega hasta el doble del umbral, para que se vea
    *cuánto* falta o cuánto sobra y no solo de qué lado se está: una muestra que
    roza el límite y otra que lo dobla piden correcciones distintas.
    """
    import cv2

    x, y = origen
    ancho, alto = 240, 10
    cv2.rectangle(image, (x, y), (x + ancho, y + alto), _NEGRO, -1)

    if state.kind is SampleKind.DYNAMIC:
        etiqueta, valor, umbral = (
            "arco",
            state.quality.arc_length,
            (state.min_trajectory_arc),
        )
        aprobado = valor is not None and valor >= umbral
        formato = ".2f"
    else:
        etiqueta, valor, umbral = (
            "sigma",
            state.quality.dispersion,
            (state.max_dispersion),
        )
        aprobado = valor is not None and valor <= umbral
        formato = ".4f"

    if valor is None:
        cv2.putText(
            image, f"{etiqueta}: --", (x, y - 2), _FUENTE, 0.45, _GRIS, 1, cv2.LINE_AA
        )
        return

    tope = umbral * 2.0
    lleno = min(1.0, valor / tope) if tope > 0 else 1.0
    color = _VERDE if aprobado else _ROJO
    cv2.rectangle(image, (x, y), (x + int(ancho * lleno), y + alto), color, -1)

    umbral_x = x + ancho // 2  # el umbral cae a la mitad de una barra de 2×.
    cv2.line(image, (umbral_x, y - 3), (umbral_x, y + alto + 3), _BLANCO, 1)
    cv2.putText(
        image,
        f"{etiqueta} {valor:{formato}} / {umbral:{formato}}",
        (x, y - 2),
        _FUENTE,
        0.45,
        color,
        1,
        cv2.LINE_AA,
    )


def _draw_estado(image: Any, state: HudState, *, alto: int, ancho: int) -> None:
    import cv2

    _panel(image, 0, alto - 78, ancho, 78)

    if state.grabando is not None:
        linea, color = f"GRABANDO  {state.grabando} frames", _ROJO
    elif state.quality.rejection is not None:
        linea, color = explain(state.quality.rejection), _AMBAR
    else:
        linea, color = "listo: la ventana serviria como muestra", _VERDE

    cv2.putText(image, linea, (18, alto - 48), _FUENTE, 0.65, color, 2, cv2.LINE_AA)
    cv2.putText(
        image,
        state.mensaje or _ATAJOS,
        (18, alto - 20),
        _FUENTE,
        0.5,
        _GRIS,
        1,
        cv2.LINE_AA,
    )


#: Se escriben sin acentos: la fuente de OpenCV es ASCII y una `ó` sale como `?`.
_ATAJOS = "ESPACIO guardar | n/p letra | m estatica/dinamica | r rehacer | q salir"

#: Siempre visible, nunca condicionada a un intento fallido. Sin ella, quien
#: prueba la demo hace una `J`, no ve nada, y concluye que el sistema falla —
#: cuando lo que pasa es que esa letra llega en la Fase 5.
_AVISO_DINAMICAS = "las 8 letras dinamicas no se reconocen aun: llegan en la Fase 5"

#: Sustituye al aviso de las dinamicas cuando la tasa cae por debajo de
#: `telemetry.min_fps`. Se cambia de mensaje en vez de anadir uno: a esa tasa,
#: que las dinamicas no esten es el menor de los problemas, y dos avisos a la vez
#: no se leen. Sin este, quien firma corrige la sena —lo unico que puede hacer—
#: cuando lo que falla es la maquina.
_AVISO_TASA_BAJA = (
    "tasa baja: la deteccion no llega. Es rendimiento, no tu sena."
    " Prueba con menos resolucion (capture.frame_width)."
)


def draw_demo_hud(image: Any, state: DemoHudState) -> None:
    """Dibuja el HUD de la demo en vivo. Modifica `image` en el lugar.

    Confianza y estado van **siempre**, no solo cuando hay letra: sin ellos, una
    ventana rechazada por confianza baja y una mano que el detector no encuentra
    se ven exactamente igual en pantalla, y depurar la demo se vuelve adivinar.
    """
    import cv2

    height, width = int(image.shape[0]), int(image.shape[1])
    _panel(image, 0, 0, width, 96)

    cv2.putText(
        image,
        f"texto:   {state.texto}",
        (18, 30),
        _FUENTE,
        0.7,
        _BLANCO,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        f"palabra: {state.palabra}",
        (18, 58),
        _FUENTE,
        0.6,
        _GRIS,
        1,
        cv2.LINE_AA,
    )

    # Arriba a la derecha y siempre presente, con la misma prominencia que el
    # texto que se está escribiendo: es el número que dice si lo que se percibe
    # como lentitud del reconocimiento es en realidad una tubería que no llega.
    lenta = state.fps_minimo is not None and tasa_insuficiente(
        state.fps_entrega, minimo=state.fps_minimo
    )
    cv2.putText(
        image,
        render_fps(entrega=state.fps_entrega, procesamiento=state.fps_procesamiento),
        (width - 250, 30),
        _FUENTE,
        0.55,
        _ROJO if lenta else _BLANCO,
        2 if lenta else 1,
        cv2.LINE_AA,
    )

    confianza = "--" if state.ultima is None else f"{state.ultima.confidence:.2f}"
    letra = "--" if state.ultima is None else state.ultima.label
    sigma = "--" if state.dispersion is None else f"{state.dispersion:.3f}"
    cv2.putText(
        image,
        f"{state.estado.value}   ultima: {letra} ({confianza})   sigma: {sigma}",
        (18, 84),
        _FUENTE,
        0.55,
        _BLANCO,
        1,
        cv2.LINE_AA,
    )

    _panel(image, 0, height - 64, width, 64)
    if state.instruccion:
        aviso, color, grosor = state.instruccion, _AMBAR, 2
    elif lenta:
        aviso, color, grosor = _AVISO_TASA_BAJA, _ROJO, 1
    else:
        aviso, color, grosor = _AVISO_DINAMICAS, _GRIS, 1
    cv2.putText(
        image,
        aviso,
        (18, height - 40),
        _FUENTE,
        0.45,
        color,
        grosor,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        state.mensaje,
        (18, height - 14),
        _FUENTE,
        0.5,
        _AMBAR,
        1,
        cv2.LINE_AA,
    )
    if state.mano is not None:
        cv2.putText(
            image,
            render_mano_demo(state.mano),
            (width - 250, 58),
            _FUENTE,
            0.5,
            _BLANCO,
            1,
            cv2.LINE_AA,
        )
    if state.aviso_mano:
        draw_hand_warning(image, AVISO_MANO_DEMO)


def render_mano_demo(mano: Handedness) -> str:
    """La línea del HUD de la demo: la mano declarada y la tecla que la cambia."""
    nombre = "derecha" if mano is Handedness.RIGHT else "izquierda"
    return f"mano: {nombre}  [m] cambia"


#: Lo que se pregunta cuando MediaPipe contradice de forma sostenida a la mano
#: declarada. Es una pregunta y no una corrección: la mano la declara la persona.
AVISO_MANO = "CAMBIASTE DE MANO? la sesion se declaro con la otra: reinicia con --mano"
#: En la demo no hace falta reiniciar: la tecla `m` cambia la mano (ADR 0037).
AVISO_MANO_DEMO = "CAMBIASTE DE MANO? la sesion esta declarada con la otra: pulsa [m]"


def draw_hand_warning(image: Any, texto: str = AVISO_MANO) -> None:
    """Banda roja, a media altura: tiene que verse aunque se esté mirando la mano."""
    import cv2

    height, width = int(image.shape[0]), int(image.shape[1])
    y = height // 2 - 24
    cv2.rectangle(image, (0, y), (width, y + 48), (30, 30, 180), -1)
    cv2.putText(
        image, texto, (18, y + 32), _FUENTE, 0.6, (255, 255, 255), 2, cv2.LINE_AA
    )


def _texto_lateralidad(side: Handedness | None) -> str:
    """La mano **declarada** de la sesión, siempre a la vista.

    Desde el ADR 0017 es la que canoniza el paso 2, así que es la que tiene que
    tener delante quien graba: si firma con la otra, lo verá aquí y en el aviso
    de `draw_hand_warning`.
    """
    if side is None:
        return "mano declarada: --"
    return f"mano declarada: {side.value}"


def _panel(image: Any, x: int, y: int, ancho: int, alto: int) -> None:
    """Franja oscura translúcida, para que el texto se lea sobre cualquier fondo."""
    import cv2

    region = image[y : y + alto, x : x + ancho]
    if region.size == 0:
        return
    # `region` es una vista sobre `image`: hay que pintar el negro en una copia y
    # mezclarla de vuelta. Rellenar la vista y mezclarla consigo misma borraría el
    # cuadro en vez de oscurecerlo.
    overlay = region.copy()
    cv2.rectangle(overlay, (0, 0), (ancho, alto), _NEGRO, -1)
    cv2.addWeighted(overlay, 0.55, region, 0.45, 0, region)
