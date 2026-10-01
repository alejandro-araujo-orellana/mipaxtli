"""`lsm-demo latencia`: la sesión guiada del desglose de latencia (ADR 0036).

Mueve el bucle en vivo igual que la demo —el generador de cuadros alimenta a
`run_segmentation`—, pero guarda en cada cuadro las marcas absolutas de sus
etapas (`latency.CuadroMedido`), pasa una `Sonda` a la segmentación y envuelve
al clasificador. Toda la aritmética es de `lsm.latency`, que es puro; aquí
viven el reloj, la cámara y el disco.

El orden de las marcas dentro de un cuadro es el del bucle: lectura,
detección, registro, dibujo, presentación (`imshow` + `waitKey`) y, al
cederlo, la segmentación, que termina cuando se pide el cuadro siguiente.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from collections.abc import Callable, Iterator
from collections.abc import Sequence as AbcSequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from lsm.classifiers.dynamic_dtw import DynamicDtwClassifier, dynamic_rows
from lsm.classifiers.registry import ClassifierRegistry
from lsm.cli import MANOS, MENSAJE_SIN_EXTRAS
from lsm.cli.demo import (
    DEFAULT_DIAGNOSTIC_DIR,
    Sesion,
    _version,
    aplicar_evento,
    calentar,
    cargar_registro,
)
from lsm.config import Config
from lsm.evaluation import PHASE2_LABELS, PHASE5_LABELS
from lsm.features import FEATURE_SPEC_VERSION
from lsm.io.camera import Camera, CameraError
from lsm.io.corpus import CorpusError, git_commit, git_dirty, load_corpus
from lsm.io.dataset import now
from lsm.io.hands import build_detector
from lsm.latency import (
    CuadroMedido,
    Escalado,
    EventoMedido,
    LlamadaClasificacion,
    avisos,
    desglosar,
    evento_medido,
    medir_edad,
    medir_escalado,
    render_reporte,
)
from lsm.preprocessing import Preprocessing
from lsm.segmentation import (
    SEGMENTATION_SPEC_VERSION,
    FrameThresholds,
    run_segmentation,
)
from lsm.telemetry import Sonda, SubStage
from lsm.tracking_diagnostics import GuidedSession, TrackingRecorder
from lsm.types import (
    FrameSlot,
    Handedness,
    InvalidFrame,
    Prediction,
    SampleKind,
    Sequence,
    WindowOrigin,
)
from lsm.vocabulary import ALPHABET, DIRECTION_PENDING_LABELS

VENTANA = "LSM — medición de latencia"
#: Las mismas teclas que la sesión guiada de `diagnosticar`.
_SALIR = frozenset({ord("q"), 27})
_BORRAR = frozenset({8, 127})
_SIGUIENTE = 32


@dataclass(frozen=True, slots=True)
class PedidoLatencia:
    """Lo que pidieron los argumentos de `lsm-demo latencia`."""

    guiada: GuidedSession
    salida: Path | None
    crudos: Path
    escalado: bool
    raiz: Path


def sesion_pedida(args: argparse.Namespace, config: Config) -> PedidoLatencia | str:
    """La sesión que pidieron los argumentos, o el error que hay que imprimir."""
    repeticiones = (
        args.repeticiones
        if args.repeticiones is not None
        else config.latency.repetitions
    )
    if repeticiones < 1:
        return f"--repeticiones tiene que ser positivo, no {repeticiones}"
    letras = config.latency.letters
    if args.letras:
        letras = tuple(x.strip().upper() for x in args.letras.split(",") if x.strip())
    validas = {label.value for label in ALPHABET}
    desconocidas = [x for x in letras if x not in validas]
    if desconocidas:
        return (
            f"--letras: {', '.join(desconocidas)} no son letras del alfabeto; las "
            f"válidas son {', '.join(sorted(validas))}"
        )
    return PedidoLatencia(
        guiada=GuidedSession(letters=letras, repetitions=repeticiones),
        salida=args.salida,
        crudos=args.crudos,
        escalado=not args.sin_escalado,
        raiz=args.raiz,
    )


@dataclass
class ClasificadorMedido:
    """El `classify` de la sesión, envuelto: mide cada llamada sin tocarla.

    Las plantillas comparadas de un trazo se cuentan al terminar la sesión
    (`llamadas`): contarlas aquí costaría una extracción más dentro del tiempo
    de la segmentación y la máquina saldría más lenta.
    """

    registro: ClassifierRegistry
    sonda: Sonda
    reloj: Callable[[], float]
    cuadro_actual: Callable[[], int]
    crudas: list[tuple[int, WindowOrigin, float, Sequence]] = field(
        default_factory=list
    )

    def __call__(self, sequence: Sequence, origin: WindowOrigin) -> Prediction:
        inicio = self.reloj()
        prediccion = self.registro(sequence, origin)
        segundos = self.reloj() - inicio
        self.sonda.sumar(SubStage.CLASIFICACION, segundos)
        self.crudas.append((self.cuadro_actual(), origin, segundos * 1000.0, sequence))
        return prediccion

    def llamadas(self) -> list[LlamadaClasificacion]:
        dinamico = self.registro.dynamic
        salida: list[LlamadaClasificacion] = []
        for visto_en, origen, ms, secuencia in self.crudas:
            plantillas = 0
            if (
                origen is WindowOrigin.DYNAMIC
                and isinstance(dinamico, DynamicDtwClassifier)
                and dynamic_rows(secuencia, dinamico.config) is not None
            ):
                plantillas = len(dinamico.templates)
            salida.append(LlamadaClasificacion(visto_en, origen.value, ms, plantillas))
        return salida


def correr(config: Config, args: argparse.Namespace) -> int:
    pedido = sesion_pedida(args, config)
    if isinstance(pedido, str):
        print(pedido)
        return 2
    if args.mano is None:
        print(
            "la sesión en vivo necesita --mano derecha o --mano izquierda: es la "
            "mano con la que vas a firmar (ADR 0017)"
        )
        return 2
    registro = cargar_registro(args.modelo, args.modelo_dinamico, config)
    return sesion_en_vivo(config, registro, pedido, mano=MANOS[args.mano])


def sesion_en_vivo(
    config: Config,
    registro: ClassifierRegistry,
    pedido: PedidoLatencia,
    *,
    mano: Handedness,
) -> int:
    """Abre la cámara, corre la sesión guiada y escribe el reporte."""
    reloj = time.perf_counter

    def ms() -> float:
        return reloj() * 1000.0

    sesion = Sesion(config=config)
    guiada = pedido.guiada
    recorder = TrackingRecorder(config=config)
    sonda = Sonda(reloj=reloj)
    cuadros: list[CuadroMedido] = []
    eventos: list[EventoMedido] = []
    clasificador = ClasificadorMedido(
        registro=registro,
        sonda=sonda,
        reloj=reloj,
        cuadro_actual=lambda: len(cuadros) - 1,
    )
    try:
        import cv2

        from lsm.io import preview
        from lsm.spelling import HandAbsent, HandPresent

        with (
            Camera.from_config(
                config.capture, thumbnail_px=config.capture.duplicate_thumbnail_px
            ) as camera,
            build_detector(config, declared_hand=mano) as detector,
        ):

            def flujo() -> Iterator[FrameSlot]:
                while True:
                    inicio = ms()
                    if cuadros:
                        # La segmentación del cuadro anterior acaba de terminar:
                        # es lo que pasó entre su `yield` y este `next()`.
                        cuadros[-1] = replace(
                            cuadros[-1],
                            segmentacion_fin_ms=inicio,
                            sub_ms={
                                k.value: v * 1000.0 for k, v in sonda.cerrar().items()
                            },
                        )
                    if guiada.finished:
                        return
                    frame = camera.read()
                    recibido = ms()
                    slot = detector.detect(frame.rgb)
                    deteccion = ms()

                    guiada.tick(recibido)
                    actual = guiada.current() if guiada.recording else None
                    registro_vel = recorder.observe(
                        slot,
                        wall_ms=recibido,
                        detector_ms=float(
                            getattr(detector, "timestamp_ms", len(cuadros))
                        ),
                        luminance=frame.mean_luminance,
                        thumbnail=frame.thumbnail,
                        state=sesion.estado_maquina.value,
                        prompt=actual[0] if actual else None,
                        repetition=actual[1] if actual else None,
                        skipped_duplicates=frame.skipped_duplicates,
                    )
                    sesion.instruccion = guiada.instruction().replace(
                        "DIAGNOSTICO", "LATENCIA"
                    )
                    registro_fin = ms()

                    imagen = frame.bgr
                    if config.capture.preview_mirror:
                        imagen = cv2.flip(imagen, 1)
                    if isinstance(slot, InvalidFrame):
                        sesion.aplicar(HandAbsent())
                    else:
                        preview.draw_landmarks(
                            imagen, slot, mirrored=config.capture.preview_mirror
                        )
                        sesion.aplicar(HandPresent())
                    preview.draw_demo_hud(imagen, sesion.hud())
                    dibujo = ms()

                    cv2.imshow(VENTANA, imagen)
                    tecla = cv2.waitKey(1) & 0xFF
                    if tecla == _SIGUIENTE:
                        guiada.press_next(recibido)
                    elif tecla in _BORRAR:
                        guiada.discard_last()
                    presentacion = ms()

                    cuadros.append(
                        CuadroMedido(
                            indice=len(cuadros),
                            inicio_ms=inicio,
                            recibido_ms=recibido,
                            deteccion_fin_ms=deteccion,
                            registro_fin_ms=registro_fin,
                            dibujo_fin_ms=dibujo,
                            presentacion_fin_ms=presentacion,
                            segmentacion_fin_ms=None,
                            driver_ms=frame.driver_timestamp_ms,
                            velocidad_ventana=registro_vel.velocity_window,
                            prompt=actual[0] if actual else None,
                            repeticion=actual[1] if actual else None,
                        )
                    )
                    if tecla in _SALIR:
                        return
                    yield slot

            try:
                sesion.fps = calentar(camera, detector, sesion, config, VENTANA)
                for evento in run_segmentation(
                    flujo(), config, clasificador, fps=sesion.fps, sonda=sonda
                ):
                    aplicar_evento(sesion, evento)
                    medido = evento_medido(evento, visto_en=len(cuadros) - 1)
                    if medido is not None:
                        eventos.append(medido)
            finally:
                cv2.destroyAllWindows()
            backend = camera.backend_name()
            bufer = camera.reported_buffer_size()
    except ImportError as error:
        print(MENSAJE_SIN_EXTRAS.format(modulo=error.name))
        return 1
    except CameraError as error:
        print(f"error de cámara: {error}")
        return 1
    except FileNotFoundError as error:
        print(f"error: {error}")
        return 1

    fps = sesion.fps or float(config.capture.camera_fps)
    llamadas = clasificador.llamadas()
    edad = medir_edad(cuadros, config.latency.fast_read_fraction)
    desglose = desglosar(cuadros, eventos, llamadas, edad, config, fps)
    marca = now().strftime("%Y-%m-%d-%H%M%S")
    metadata = _metadatos(config, registro, guiada, fps, backend, bufer, reloj)

    # La sesión en vivo no se puede repetir igual: se escribe ANTES del
    # benchmark, que lee el dataset entero y puede fallar o interrumpirse.
    carpeta = pedido.crudos / f"latencia-{marca}"
    carpeta.mkdir(parents=True, exist_ok=True)
    # `Any`: cuatro tipos de dataclass distintos que solo comparten `asdict`.
    tablas: tuple[tuple[str, AbcSequence[Any]], ...] = (
        ("cuadros", cuadros),
        ("eventos", eventos),
        ("llamadas", llamadas),
        ("muestras", desglose.muestras),
    )
    for nombre, filas in tablas:
        (carpeta / f"{nombre}.jsonl").write_text(
            "".join(json.dumps(asdict(f), ensure_ascii=False) + "\n" for f in filas),
            encoding="utf-8",
        )
    salida = pedido.salida or DEFAULT_DIAGNOSTIC_DIR / f"latencia-{marca}.md"
    salida.parent.mkdir(parents=True, exist_ok=True)

    def escribir(escalado: Escalado | str) -> None:
        salida.write_text(
            render_reporte(
                metadata, desglose, cuadros, llamadas, edad, escalado, config, fps
            ),
            encoding="utf-8",
        )

    escribir("pendiente: el benchmark del DTW todavía no corrió")
    print(f"sesión escrita en {salida}; datos crudos en {carpeta}")
    try:
        escalado = _escalado(config, pedido)
    except (Exception, KeyboardInterrupt) as error:
        escalado = f"omitido: el benchmark no terminó ({error!r})"
    escribir(escalado)

    for aviso in avisos(desglose, edad, config, fps):
        print(aviso)
    print(f"reporte escrito en {salida}")
    return 0


def _escalado(config: Config, pedido: PedidoLatencia) -> Escalado | str:
    """El benchmark del DTW, o el motivo por el que no se corrió."""
    if not pedido.escalado:
        return "omitido: --sin-escalado"
    try:
        corpus = load_corpus(
            pedido.raiz,
            PHASE2_LABELS,
            allow_synthetic=False,
            preprocessing=Preprocessing.from_config(config, config.capture.camera_fps),
            exclude_before=config.corpus.exclude_before,
            dynamic_labels=PHASE5_LABELS,
        )
    except CorpusError as error:
        return f"omitido: no se pudo leer {pedido.raiz} ({error})"
    bloqueadas = {label.value for label in DIRECTION_PENDING_LABELS}
    dinamicas = [
        s
        for s in corpus.samples
        if s.kind is SampleKind.DYNAMIC
        and s.label in PHASE5_LABELS
        and s.label not in bloqueadas
    ]
    print(f"midiendo el escalado del DTW sobre {len(dinamicas)} trazos...")
    escalado = medir_escalado(dinamicas, config, time.perf_counter)
    if escalado is None:
        return f"omitido: sin trazos dinámicos en {pedido.raiz}"
    return escalado


def _metadatos(
    config: Config,
    registro: ClassifierRegistry,
    guiada: GuidedSession,
    fps: float,
    backend: str,
    bufer: float | None,
    reloj: Callable[[], float],
) -> dict[str, object]:
    """Commit, máquina y configuración con la que se midió (spec §4)."""
    inicio = reloj()
    for _ in range(1000):
        reloj()
    llamada_us = (reloj() - inicio) * 1000.0  # 1000 llamadas → µs por llamada
    dinamico = registro.dynamic
    umbrales = FrameThresholds.from_config(config, fps)
    commit = git_commit(Path.cwd()) or "desconocido"
    match git_dirty(Path.cwd()):
        case True:
            commit += " (con cambios sin confirmar)"
        case None:
            commit += " (estado del árbol desconocido)"
        case False:
            pass

    def volcado(seccion: dict[str, object]) -> str:
        return json.dumps(seccion, ensure_ascii=False)

    return {
        "fecha": now().isoformat(),
        "commit": commit,
        "máquina": f"{platform.platform()} · Python {platform.python_version()}",
        "opencv": _version("opencv-python"),
        "mediapipe": _version("mediapipe"),
        "cámara (backend)": backend,
        "CAP_PROP_BUFFERSIZE": "no informado" if bufer is None else f"{bufer:g}",
        "fps medidos al arrancar": f"{fps:.1f}",
        "letras": " ".join(guiada.letters),
        "repeticiones por letra": guiada.repetitions,
        "repeticiones descartadas": (
            ", ".join(f"{a}#{n}" for a, n in guiada.discarded) or "ninguna"
        ),
        "FEATURE_SPEC_VERSION": FEATURE_SPEC_VERSION,
        "SEGMENTATION_SPEC_VERSION": SEGMENTATION_SPEC_VERSION,
        "plantillas DTW": (
            len(dinamico.templates)
            if isinstance(dinamico, DynamicDtwClassifier)
            else "sin modelo dinámico"
        ),
        "sobrecosto de la sonda": (
            f"~{llamada_us:.2f} µs por llamada al reloj, ~8 llamadas por cuadro"
        ),
        "capture": volcado(config.capture.model_dump(mode="json")),
        "segmentation (ms)": volcado(config.segmentation.model_dump(mode="json")),
        "segmentation (cuadros a la tasa medida)": volcado(asdict(umbrales)),
        "dtw": volcado(config.dtw.model_dump(mode="json")),
        "smoothing": volcado(config.smoothing.model_dump(mode="json")),
        "plausibility": volcado(config.plausibility.model_dump(mode="json")),
        "latency": volcado(config.latency.model_dump(mode="json")),
    }
