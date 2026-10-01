"""Desglose de la latencia percibida (`lsm-demo latencia`, ADR 0036).

Desde que la mano termina la seña hasta que la letra aparece en pantalla, por
etapa, separando el **cómputo** de la **espera por diseño**. Todo lo que aquí
se calcula sale de marcas absolutas por cuadro que guarda el CLI
(`CuadroMedido`): las duraciones se derivan restándolas, así que suman el bucle
exacto y el total se reparte sin resto.

Código puro: sin cámara, sin disco, sin `time`. El reloj y la I/O son del CLI
(`lsm.cli.latencia`).
"""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence as AbcSequence
from dataclasses import dataclass, field
from enum import StrEnum
from itertools import pairwise
from typing import Final

from lsm.config import Config
from lsm.segmentation import (
    EvidenceAccumulated,
    FrameThresholds,
    LetterEmitted,
    RejectionReason,
    SegmentationEvent,
    StateChanged,
    WindowDynamic,
    WindowRejected,
    WindowStable,
    frames_from_ms,
)
from lsm.telemetry import SubStage, percentil
from lsm.tracking_diagnostics import last_moving_frame
from lsm.types import WindowOrigin

#: Las etapas del bucle de la sesión de latencia, en orden. Cubren el bucle
#: entero: su suma es el tiempo entre dos `inicio_ms` consecutivos.
ETAPAS_DEL_BUCLE: Final = (
    "camara",
    "deteccion",
    "registro",
    "dibujo",
    "presentacion",
    "segmentacion",
)

#: Lo que la sonda reparte dentro de `segmentacion`, más el residuo.
SUBETAPAS: Final = (*(s.value for s in SubStage), "maquina")


@dataclass(frozen=True, slots=True)
class CuadroMedido:
    """Un cuadro del bucle, con las marcas absolutas de cada etapa.

    Todas en ms del mismo reloj (`perf_counter` en vivo). `segmentacion_fin_ms`
    es el `inicio_ms` del cuadro siguiente: la segmentación de este cuadro
    corre entre que se cede y que se pide el próximo. `None` en el último, que
    la sesión no llegó a consumir.
    """

    indice: int
    inicio_ms: float
    recibido_ms: float
    deteccion_fin_ms: float
    registro_fin_ms: float
    dibujo_fin_ms: float
    presentacion_fin_ms: float
    segmentacion_fin_ms: float | None
    #: `CameraFrame.driver_timestamp_ms`: otro reloj, solo valen diferencias.
    driver_ms: float | None = None
    #: Lo que midió la sonda en este cuadro, en ms, por `SubStage.value`.
    sub_ms: Mapping[str, float] = field(default_factory=dict)
    #: Velocidad de ventana (`velocity_window_ms`) por segundo de reloj real,
    #: la misma del diagnóstico de tracking (§5.1).
    velocidad_ventana: float | None = None
    prompt: str | None = None
    repeticion: int | None = None

    @property
    def lectura_ms(self) -> float:
        """Lo que tardó `camera.read()`: casi cero si el cuadro ya estaba en cola."""
        return self.recibido_ms - self.inicio_ms

    def etapas(self) -> dict[str, float]:
        """Duración de cada etapa en ms; con segmentación, también sus partes."""
        etapas = {
            "camara": self.lectura_ms,
            "deteccion": self.deteccion_fin_ms - self.recibido_ms,
            "registro": self.registro_fin_ms - self.deteccion_fin_ms,
            "dibujo": self.dibujo_fin_ms - self.registro_fin_ms,
            "presentacion": self.presentacion_fin_ms - self.dibujo_fin_ms,
        }
        if self.segmentacion_fin_ms is None:
            return etapas
        segmentacion = self.segmentacion_fin_ms - self.presentacion_fin_ms
        etapas["segmentacion"] = segmentacion
        for sub in SubStage:
            etapas[sub.value] = self.sub_ms.get(sub.value, 0.0)
        # Por diferencia, con piso en cero: el reloj de la sonda y el del bucle
        # son el mismo, pero un redondeo no debe dar una máquina negativa.
        etapas["maquina"] = max(0.0, segmentacion - sum(self.sub_ms.values()))
        return etapas


class TipoEvento(StrEnum):
    """Los eventos de la segmentación que el desglose necesita."""

    LETTER_EMITTED = "LetterEmitted"
    WINDOW_DYNAMIC = "WindowDynamic"
    WINDOW_STABLE = "WindowStable"
    EVIDENCE_ACCUMULATED = "EvidenceAccumulated"
    WINDOW_REJECTED = "WindowRejected"
    STATE_CHANGED = "StateChanged"


@dataclass(frozen=True, slots=True)
class EventoMedido:
    """Un evento de la segmentación, sin ventanas: solo índices y largos.

    `cuadro` es el `frame_index` del evento; `visto_en`, el cuadro del bucle
    en que se consumió. Difieren cuando la máquina sostuvo un hueco y lo
    resolvió después.
    """

    tipo: TipoEvento
    cuadro: int
    visto_en: int
    etiqueta: str | None = None
    origen: str | None = None
    largo_ventana: int = 0
    inicio_ventana: int = 0
    motivo: str | None = None
    anterior: str | None = None
    actual: str | None = None


def evento_medido(evento: SegmentationEvent, visto_en: int) -> EventoMedido | None:
    """Lo que el desglose guarda de un evento, o `None` si no lo usa."""
    match evento:
        case LetterEmitted(frame_index=i, prediction=p, window=w, origin=o):
            return EventoMedido(
                tipo=TipoEvento.LETTER_EMITTED,
                cuadro=i,
                visto_en=visto_en,
                etiqueta=p.label,
                origen=o.value,
                largo_ventana=len(w),
            )
        case WindowDynamic(frame_index=i, window=w, start_frame_index=s):
            return EventoMedido(
                tipo=TipoEvento.WINDOW_DYNAMIC,
                cuadro=i,
                visto_en=visto_en,
                largo_ventana=len(w),
                inicio_ventana=s,
            )
        case WindowStable(frame_index=i, window=w):
            return EventoMedido(
                tipo=TipoEvento.WINDOW_STABLE,
                cuadro=i,
                visto_en=visto_en,
                largo_ventana=len(w),
            )
        case EvidenceAccumulated(frame_index=i, prediction=p, window=w):
            return EventoMedido(
                tipo=TipoEvento.EVIDENCE_ACCUMULATED,
                cuadro=i,
                visto_en=visto_en,
                etiqueta=p.label,
                largo_ventana=len(w),
            )
        case WindowRejected(frame_index=i, reason=r):
            return EventoMedido(
                tipo=TipoEvento.WINDOW_REJECTED,
                cuadro=i,
                visto_en=visto_en,
                motivo=r.value,
            )
        case StateChanged(frame_index=i, previous=a, current=b):
            return EventoMedido(
                tipo=TipoEvento.STATE_CHANGED,
                cuadro=i,
                visto_en=visto_en,
                anterior=a.value,
                actual=b.value,
            )
        case _:
            return None


@dataclass(frozen=True, slots=True)
class LlamadaClasificacion:
    """Una llamada al clasificador: cuándo, por qué ruta, cuánto y contra cuántas."""

    visto_en: int
    origen: str
    ms: float
    #: Plantillas DTW comparadas; 0 en el kNN o en un trazo que no se pudo
    #: remuestrear.
    plantillas: int


@dataclass(frozen=True, slots=True)
class EdadCuadros:
    """Edad de los cuadros al llegar al bucle y búfer efectivo (spec §2.2)."""

    #: Exceso de edad sobre el cuadro más fresco, en ms, por cuadro con marca.
    edades_ms: tuple[float, ...]
    #: Cuadros en cola delante de cada uno: `round(edad / intervalo_driver)`.
    bufer: tuple[int, ...]
    intervalo_driver_ms: float | None
    #: Fracción de lecturas que volvieron en menos de `fast_read_fraction` del
    #: intervalo del bucle: el respaldo cuando no hay marca.
    lecturas_en_cola: float | None
    medible: bool
    por_cuadro: Mapping[int, float]


def intervalo_del_bucle(cuadros: AbcSequence[CuadroMedido]) -> float | None:
    """Mediana del intervalo entre llegadas consecutivas, en ms."""
    intervalos = [b.recibido_ms - a.recibido_ms for a, b in pairwise(cuadros)]
    return percentil(intervalos, 0.5) if intervalos else None


def medir_edad(
    cuadros: AbcSequence[CuadroMedido], fast_read_fraction: float
) -> EdadCuadros:
    """La edad de cada cuadro y el búfer efectivo, o lo que se pueda saber.

    El reloj del driver y el del bucle tienen un desfase desconocido, así que
    la edad absoluta no se puede saber: se reporta el **exceso** de
    `recibido − marca` sobre el mínimo de la sesión. Es lo que crece si hay
    cola. Las marcas que no avanzan se descartan; con menos de dos válidas no
    hay edad.
    """
    intervalo = intervalo_del_bucle(cuadros)
    en_cola = (
        sum(1 for c in cuadros if c.lectura_ms < fast_read_fraction * intervalo)
        / len(cuadros)
        if intervalo is not None and intervalo > 0.0 and cuadros
        else None
    )

    validos: list[tuple[CuadroMedido, float]] = []
    for c in cuadros:
        marca = c.driver_ms
        if marca is None or (validos and marca <= validos[-1][1]):
            continue
        validos.append((c, marca))
    if len(validos) < 2:
        return EdadCuadros((), (), None, en_cola, False, {})

    desfases = [c.recibido_ms - marca for c, marca in validos]
    base = min(desfases)
    edades = tuple(d - base for d in desfases)
    intervalo_driver = percentil([b - a for (_, a), (_, b) in pairwise(validos)], 0.5)
    return EdadCuadros(
        edades_ms=edades,
        bufer=tuple(round(e / intervalo_driver) for e in edades),
        intervalo_driver_ms=intervalo_driver,
        lecturas_en_cola=en_cola,
        medible=True,
        por_cuadro={c.indice: e for (c, _), e in zip(validos, edades, strict=True)},
    )


class Causa(StrEnum):
    """Por qué esperó la máquina cada cuadro de B (spec §3.3)."""

    ESTABILIDAD = "estabilidad"
    ACUMULACION = "acumulacion"
    COOLDOWN_RECHAZO = "cooldown_rechazo"
    CERROJO = "cerrojo"
    REPOSO_DE_CIERRE = "reposo_de_cierre"
    HUECO_SOSTENIDO = "hueco_sostenido"
    OTRA = "otra"


#: Rechazos que suspenden la clasificación `reject_cooldown_frames` cuadros.
_SUSPENDEN: Final = frozenset(
    {
        RejectionReason.LOW_CONFIDENCE.value,
        RejectionReason.UNSTABLE_WINDOW.value,
        RejectionReason.REPEATED_LETTER.value,
        RejectionReason.FINAL_POSE_OF_REJECTED_STROKE.value,
    }
)
#: De ellos, los que son un cerrojo y no una duda del clasificador.
_CERROJOS: Final = frozenset(
    {
        RejectionReason.REPEATED_LETTER.value,
        RejectionReason.FINAL_POSE_OF_REJECTED_STROKE.value,
    }
)


@dataclass(frozen=True, slots=True)
class Repeticion:
    """Un tramo de la sesión guiada: los cuadros `[inicio, fin)` de una petición."""

    prompt: str
    repeticion: int
    inicio: int
    fin: int


def repeticiones(cuadros: AbcSequence[CuadroMedido]) -> tuple[Repeticion, ...]:
    """Los tramos de cada (letra, repetición); si se rehízo, solo el último.

    BACKSPACE vuelve a pedir la repetición anterior: sus primeros cuadros
    fueron el intento que se descartó.
    """
    tramos: dict[tuple[str, int], Repeticion] = {}
    actual: tuple[str, int] | None = None
    inicio = 0
    for c in cuadros:
        if c.prompt is None or c.repeticion is None:
            actual = None
            continue
        clave = (c.prompt, c.repeticion)
        if clave != actual:
            actual, inicio = clave, c.indice
        tramos[clave] = Repeticion(clave[0], clave[1], inicio, c.indice + 1)
    return tuple(sorted(tramos.values(), key=lambda r: r.inicio))


@dataclass(frozen=True, slots=True)
class Muestra:
    """Una letra bien emitida, con su latencia repartida en A + B + C + D."""

    prompt: str
    repeticion: int
    dinamica: bool
    #: Cuadro del fin de la seña (spec §3.1).
    fin: int
    #: `frame_index` de la emisión y cuadro del bucle en que se consumió.
    emision: int
    visto_en: int
    a_ms: float
    a_medida: bool
    b_ms: float
    b_por_causa: Mapping[str, float]
    b_cuadros_por_causa: Mapping[str, int]
    b_cuadros: int
    #: Cuadros de B cuya lectura de cámara volvió casi al instante.
    b_limitados_por_computo: int
    c_ms: float
    c_por_etapa: Mapping[str, float]
    d_ms: float
    d_por_etapa: Mapping[str, float]
    llamadas_knn: int

    @property
    def total_ms(self) -> float:
        return self.a_ms + self.b_ms + self.c_ms + self.d_ms


@dataclass(frozen=True, slots=True)
class Desglose:
    muestras: tuple[Muestra, ...]
    #: (letra, repetición) sin ninguna emisión de la letra pedida.
    sin_letra: tuple[tuple[str, int], ...]
    #: (letra, repetición, emitida) por cada emisión de otra letra.
    erroneas: tuple[tuple[str, int, str], ...]
    #: (letra, repetición) emitida bien pero sin fin de seña ubicable o sin el
    #: cuadro siguiente que la mostraría (la sesión se cortó).
    sin_fin: tuple[tuple[str, int], ...]


def espera_dinamica_esperada_ms(config: Config, fps: float) -> float:
    """B esperado en una dinámica que para en seco (spec §3.3).

    Desde el último cuadro en movimiento (ventana de `velocity_window_ms`) la
    ventana de cierre sigue viendo el trazo `closing − velocity` cuadros más, y
    después hacen falta `motion_confirm_low` cuadros de reposo:
    `L + c − v` cuadros a la tasa de la sesión.
    """
    s = config.segmentation
    cuadros = (
        frames_from_ms(s.motion_confirm_low_ms, fps)
        + frames_from_ms(s.closing_window_ms, fps)
        - frames_from_ms(s.velocity_window_ms, fps)
    )
    return cuadros * 1000.0 / fps


def desglosar(
    cuadros: AbcSequence[CuadroMedido],
    eventos: AbcSequence[EventoMedido],
    llamadas: AbcSequence[LlamadaClasificacion],
    edad: EdadCuadros,
    config: Config,
    fps: float,
) -> Desglose:
    """Reparte la latencia de cada letra bien emitida (spec §3)."""
    for i, c in enumerate(cuadros):
        if c.indice != i:
            msg = f"el cuadro en la posición {i} dice ser el {c.indice}"
            raise ValueError(msg)
    umbrales = FrameThresholds.from_config(config, fps)
    velocidades = [c.velocidad_ventana for c in cuadros]
    intervalo = intervalo_del_bucle(cuadros)
    rapida = (
        config.latency.fast_read_fraction * intervalo if intervalo is not None else None
    )

    muestras: list[Muestra] = []
    sin_letra: list[tuple[str, int]] = []
    erroneas: list[tuple[str, int, str]] = []
    sin_fin: list[tuple[str, int]] = []
    for rep in repeticiones(cuadros):
        propias = [
            e
            for e in eventos
            if e.tipo is TipoEvento.LETTER_EMITTED
            and rep.inicio <= e.visto_en < rep.fin
        ]
        erroneas.extend(
            (rep.prompt, rep.repeticion, e.etiqueta or "")
            for e in propias
            if e.etiqueta != rep.prompt
        )
        emision = next((e for e in propias if e.etiqueta == rep.prompt), None)
        if emision is None:
            sin_letra.append((rep.prompt, rep.repeticion))
            continue
        dinamica = emision.origen == WindowOrigin.DYNAMIC.value
        fin: int | None
        llegada: int | None
        if dinamica:
            fin = _fin_dinamica(eventos, emision, velocidades, rep.inicio, config)
            llegada = fin
        else:
            estable = _fin_estatica(eventos, emision)
            fin, llegada = estable if estable is not None else (None, None)
        j = emision.visto_en
        if (
            fin is None
            or llegada is None
            or j + 1 >= len(cuadros)
            or cuadros[j].segmentacion_fin_ms is None
        ):
            sin_fin.append((rep.prompt, rep.repeticion))
            continue
        causas = (
            dict.fromkeys(range(fin + 1, emision.cuadro + 1), Causa.REPOSO_DE_CIERRE)
            if dinamica
            else _causas_estaticas(eventos, fin, llegada, emision.cuadro, umbrales)
        )
        muestras.append(
            _muestra(
                rep, emision, fin, dinamica, causas, cuadros, llamadas, edad, rapida
            )
        )
    return Desglose(
        muestras=tuple(muestras),
        sin_letra=tuple(sin_letra),
        erroneas=tuple(erroneas),
        sin_fin=tuple(sin_fin),
    )


def _fin_dinamica(
    eventos: AbcSequence[EventoMedido],
    emision: EventoMedido,
    velocidades: AbcSequence[float | None],
    inicio: int,
    config: Config,
) -> int | None:
    """El último cuadro en movimiento antes del `WindowDynamic` de la emisión."""
    trazo = next(
        (
            e
            for e in eventos
            if e.tipo is TipoEvento.WINDOW_DYNAMIC and e.cuadro == emision.cuadro
        ),
        None,
    )
    if trazo is None:
        return None
    return last_moving_frame(
        velocidades, trazo.cuadro, inicio, config.segmentation.motion_threshold_per_s
    )


def _fin_estatica(
    eventos: AbcSequence[EventoMedido], emision: EventoMedido
) -> tuple[int, int] | None:
    """(llegada a la pose, cuadro del `WindowStable`) del episodio de la emisión.

    El último `WindowStable` antes de la emisión. Si entre los dos la máquina
    salió de STABLE, el episodio se rompió y no hay llegada que atribuir.
    """
    posicion = list(eventos).index(emision)
    for e in reversed(eventos[:posicion]):
        if e.tipo is TipoEvento.STATE_CHANGED and e.anterior == "STABLE":
            return None
        if e.tipo is TipoEvento.WINDOW_STABLE:
            return e.cuadro - e.largo_ventana + 1, e.cuadro
    return None


def _causas_estaticas(
    eventos: AbcSequence[EventoMedido],
    fin: int,
    estable: int,
    emision: int,
    umbrales: FrameThresholds,
) -> dict[int, Causa]:
    """La causa de cada cuadro `fin+1 … emision` de una estática (spec §3.3)."""
    acumulados = {
        e.cuadro
        for e in eventos
        if e.tipo is TipoEvento.EVIDENCE_ACCUMULATED and fin < e.cuadro <= emision
    }
    suspendidos: dict[int, Causa] = {}
    for e in eventos:
        if (
            e.tipo is TipoEvento.WINDOW_REJECTED
            and fin < e.cuadro <= emision
            and e.motivo in _SUSPENDEN
        ):
            causa = Causa.CERROJO if e.motivo in _CERROJOS else Causa.COOLDOWN_RECHAZO
            for k in range(e.cuadro, e.cuadro + umbrales.reject_cooldown_frames + 1):
                suspendidos[k] = causa
    causas: dict[int, Causa] = {}
    for i in range(fin + 1, emision + 1):
        if i <= estable:
            causas[i] = Causa.ESTABILIDAD
        elif i in acumulados:
            causas[i] = Causa.ACUMULACION
        elif i in suspendidos:
            causas[i] = suspendidos[i]
        elif i == emision:
            # El cuadro que emite llegó esperando lo mismo que el anterior.
            causas[i] = causas.get(i - 1, Causa.ESTABILIDAD)
        else:
            causas[i] = Causa.OTRA
    return causas


def _muestra(
    rep: Repeticion,
    emision: EventoMedido,
    fin: int,
    dinamica: bool,
    causas: Mapping[int, Causa],
    cuadros: AbcSequence[CuadroMedido],
    llamadas: AbcSequence[LlamadaClasificacion],
    edad: EdadCuadros,
    rapida: float | None,
) -> Muestra:
    j = emision.visto_en
    b_ms: dict[str, float] = {}
    b_n: dict[str, int] = {}
    for i, causa in causas.items():
        dt = cuadros[i].recibido_ms - cuadros[i - 1].recibido_ms
        b_ms[causa.value] = b_ms.get(causa.value, 0.0) + dt
        b_n[causa.value] = b_n.get(causa.value, 0) + 1
    if j > emision.cuadro:
        hueco = Causa.HUECO_SOSTENIDO.value
        b_ms[hueco] = cuadros[j].recibido_ms - cuadros[emision.cuadro].recibido_ms
        b_n[hueco] = j - emision.cuadro

    actual, siguiente = cuadros[j], cuadros[j + 1]
    fin_seg = actual.segmentacion_fin_ms
    if fin_seg is None:  # lo descartó `desglosar`; aquí solo se estrecha el tipo
        msg = f"el cuadro {j} no tiene segmentación medida"
        raise ValueError(msg)
    etapas_d = siguiente.etapas()
    return Muestra(
        prompt=rep.prompt,
        repeticion=rep.repeticion,
        dinamica=dinamica,
        fin=fin,
        emision=emision.cuadro,
        visto_en=j,
        a_ms=edad.por_cuadro.get(fin, 0.0),
        a_medida=fin in edad.por_cuadro,
        b_ms=cuadros[j].recibido_ms - cuadros[fin].recibido_ms,
        b_por_causa=b_ms,
        b_cuadros_por_causa=b_n,
        b_cuadros=j - fin,
        b_limitados_por_computo=sum(
            1
            for i in range(fin + 1, j + 1)
            if rapida is not None and cuadros[i].lectura_ms < rapida
        ),
        c_ms=fin_seg - actual.recibido_ms,
        c_por_etapa={k: v for k, v in actual.etapas().items() if k != "camara"},
        d_ms=siguiente.presentacion_fin_ms - siguiente.inicio_ms,
        d_por_etapa={k: etapas_d[k] for k in ETAPAS_DEL_BUCLE[:5]},
        llamadas_knn=sum(
            1
            for ll in llamadas
            if ll.origen == WindowOrigin.STABLE.value
            and rep.inicio <= ll.visto_en <= j
        ),
    )
