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

from lsm.segmentation import (
    EvidenceAccumulated,
    LetterEmitted,
    SegmentationEvent,
    StateChanged,
    WindowDynamic,
    WindowRejected,
    WindowStable,
)
from lsm.telemetry import SubStage, percentil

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
