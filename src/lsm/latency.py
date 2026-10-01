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

import math
from collections.abc import Callable, Mapping
from collections.abc import Sequence as AbcSequence
from dataclasses import dataclass, field
from enum import StrEnum
from itertools import pairwise
from typing import Final

from lsm.classifiers.dynamic_dtw import (
    DynamicDtwClassifier,
    Rows,
    Template,
    dtw_distance,
    dynamic_rows,
    label_distances,
)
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
from lsm.types import Sample, WindowOrigin
from lsm.vocabulary import DYNAMIC_LABELS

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
        # `fin` es el fin de la seña; `estable`, el cuadro del `WindowStable`
        # (solo en estáticas: hasta él, la espera es la estabilidad).
        fin: int | None
        estable: int | None
        if dinamica:
            fin = _fin_dinamica(eventos, emision, velocidades, rep.inicio, config)
            estable = fin
        else:
            episodio = _fin_estatica(eventos, emision)
            fin, estable = episodio if episodio is not None else (None, None)
        j = emision.visto_en
        if (
            fin is None
            or estable is None
            or j + 1 >= len(cuadros)
            or cuadros[j].segmentacion_fin_ms is None
        ):
            sin_fin.append((rep.prompt, rep.repeticion))
            continue
        causas = (
            dict.fromkeys(range(fin + 1, emision.cuadro + 1), Causa.REPOSO_DE_CIERRE)
            if dinamica
            else _causas_estaticas(eventos, fin, estable, emision.cuadro, umbrales)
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

    La llegada es el cuadro **anterior** a la ventana: `_stable_window` toma
    `stable_run` cuadros y deja fuera el más viejo de los pares estables, que
    es el cuadro al que la mano llegó. Así la estabilidad dura los
    `stable_frames` de su nominal, como el reposo de cierre de una dinámica se
    cuenta desde su último cuadro en movimiento.
    """
    posicion = list(eventos).index(emision)
    for e in reversed(eventos[:posicion]):
        if e.tipo is TipoEvento.STATE_CHANGED and e.anterior == "STABLE":
            return None
        if e.tipo is TipoEvento.WINDOW_STABLE:
            return e.cuadro - e.largo_ventana, e.cuadro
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
            if ll.origen == WindowOrigin.STABLE.value and rep.inicio <= ll.visto_en <= j
        ),
    )


# --------------------------------------------------------------------------- #
# Resumen y reporte (spec §3.5)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class Cuantiles:
    """Una serie resumida en los percentiles de `latency.percentiles`."""

    n: int
    valores: tuple[float, ...]


def cuantiles(valores: AbcSequence[float], qs: AbcSequence[float]) -> Cuantiles:
    """Una serie vacía da `n = 0` y un NaN por percentil: la tabla conserva
    sus columnas y la celda dice «—»."""
    if not valores:
        return Cuantiles(0, tuple(math.nan for _ in qs))
    return Cuantiles(len(valores), tuple(percentil(valores, q) for q in qs))


_DINAMICAS: Final = frozenset(label.value for label in DYNAMIC_LABELS)
_CLASES: Final = (("estáticas", False), ("dinámicas", True))


def _q(c: Cuantiles, decimales: int = 1) -> list[str]:
    """Una celda por percentil, «—» donde no hay dato."""
    return ["—" if math.isnan(v) else f"{v:.{decimales}f}" for v in c.valores]


def avisos(
    desglose: Desglose, edad: EdadCuadros, config: Config, fps: float
) -> list[str]:
    """Lo que hay que mirar antes de citar los números."""
    salida: list[str] = []
    dinamicas = [m.b_ms for m in desglose.muestras if m.dinamica]
    if dinamicas:
        mediana = percentil(dinamicas, 0.5)
        esperado = espera_dinamica_esperada_ms(config, fps)
        if abs(mediana - esperado) > config.latency.dynamic_wait_tolerance_ms:
            salida.append(
                f"AVISO: la mediana de B de dinámicas es {mediana:.0f} ms y lo "
                f"esperado es {esperado:.0f} ms (tolerancia "
                f"{config.latency.dynamic_wait_tolerance_ms:.0f} ms). Revisar antes "
                "de citar: el fin de seña o el cierre no miden lo que se cree."
            )
    if not edad.medible:
        salida.append(
            "AVISO: el driver no dio marcas de tiempo; la edad del cuadro (A) no "
            "es medible y vale 0 en el total."
        )
    for nombre, es_dinamica in _CLASES:
        if not any(m.dinamica == es_dinamica for m in desglose.muestras):
            salida.append(f"AVISO: ninguna muestra de {nombre}.")
    return salida


def render_reporte(
    metadata: Mapping[str, object],
    desglose: Desglose,
    cuadros: AbcSequence[CuadroMedido],
    llamadas: AbcSequence[LlamadaClasificacion],
    edad: EdadCuadros,
    escalado: Escalado | str | None,
    config: Config,
    fps: float,
) -> str:
    """El reporte completo en Markdown (spec §3.5 y §4)."""
    qs = config.latency.percentiles
    cab_q = [f"p{round(q * 100)}" for q in qs]
    lineas = ["# Desglose de la latencia percibida", ""]
    lineas += [f"- **{k}**: {v}" for k, v in metadata.items()]
    lineas.append("")
    for aviso in avisos(desglose, edad, config, fps):
        lineas += [f"> {aviso}", ""]

    lineas += _seccion_total(desglose, qs, cab_q)
    lineas += _seccion_espera(desglose, config, fps, qs, cab_q)
    lineas += _seccion_etapas(cuadros, qs, cab_q)
    lineas += _seccion_clasificacion(desglose, llamadas, qs, cab_q)
    lineas += _seccion_edad(edad, qs, cab_q)

    lineas += ["## 6. Escalado del DTW", ""]
    if escalado is None or isinstance(escalado, str):
        lineas.append(escalado or "omitido")
    else:
        lineas += render_escalado(escalado, cab_q)
    lineas += [
        "",
        "## 7. Lo que no se mide",
        "",
        "- La latencia del sensor y del USB antes de que `read()` devuelva el "
        "cuadro: la edad (A) es el exceso sobre el cuadro más fresco, no la "
        "absoluta.",
        "- El refresco de pantalla y el compositor después de `imshow`.",
        "",
    ]
    return "\n".join(lineas)


def _seccion_total(
    desglose: Desglose, qs: AbcSequence[float], cab_q: AbcSequence[str]
) -> list[str]:
    filas: list[list[str]] = []
    for nombre, din in _CLASES:
        ms = [m for m in desglose.muestras if m.dinamica == din]
        fila = [nombre, str(len(ms))]
        for valores in (
            [m.total_ms for m in ms],
            [m.a_ms for m in ms],
            [m.b_ms for m in ms],
            [m.c_ms for m in ms],
            [m.d_ms for m in ms],
        ):
            fila += _q(cuantiles(valores, qs))
        filas.append(fila)
    cabeceras = [
        "clase",
        "n",
        *[f"total {c}" for c in cab_q],
        *[f"{p} {c}" for p in "ABCD" for c in cab_q],
    ]
    return [
        "## 1. Total: fin de seña → letra en pantalla (ms)",
        "",
        "A = edad del cuadro de fin; B = espera por diseño; C = cómputo del cuadro "
        "que emite (incluye su preview, que se dibuja antes de segmentar); D = el "
        "cuadro siguiente hasta `imshow`. A + B + C + D = total.",
        "",
        _tabla(cabeceras, filas),
        "",
        f"Sin letra: {len(desglose.sin_letra)} · letra equivocada: "
        f"{len(desglose.erroneas)} · sin fin ubicable o sesión cortada: "
        f"{len(desglose.sin_fin)}.",
        "",
        *_tabla_c_y_d(desglose, qs, cab_q),
    ]


def _tabla_c_y_d(
    desglose: Desglose, qs: AbcSequence[float], cab_q: AbcSequence[str]
) -> list[str]:
    """C y D de cada emisión, por etapa (spec §3.5).

    La §3 promedia todos los cuadros, y ahí el costo del que emite —sobre
    todo la clasificación— se diluye entre los que no clasifican nada. Las
    subetapas van sangradas bajo `segmentacion`: ya están dentro de ella y no
    se suman aparte.
    """
    filas: list[list[str]] = []
    partes = (
        ("C", "c_por_etapa", (*ETAPAS_DEL_BUCLE[1:], *SUBETAPAS)),
        ("D", "d_por_etapa", ETAPAS_DEL_BUCLE[:5]),
    )
    for letra, atributo, etapas in partes:
        for etapa in etapas:
            sangria = "  " if etapa in SUBETAPAS else ""
            fila = [f"{letra} · {sangria}{etapa}"]
            for _, din in _CLASES:
                valores = [
                    getattr(m, atributo)[etapa]
                    for m in desglose.muestras
                    if m.dinamica == din and etapa in getattr(m, atributo)
                ]
                fila += _q(cuantiles(valores, qs), 2)
            filas.append(fila)
    return [
        "### C y D por etapa, en el cuadro que emite (ms)",
        "",
        _tabla(["etapa", *[f"{n} {c}" for n, _ in _CLASES for c in cab_q]], filas),
        "",
    ]


def _seccion_espera(
    desglose: Desglose,
    config: Config,
    fps: float,
    qs: AbcSequence[float],
    cab_q: AbcSequence[str],
) -> list[str]:
    nominal = _nominales(config, fps)
    filas: list[list[str]] = []
    for nombre, din in _CLASES:
        ms = [m for m in desglose.muestras if m.dinamica == din]
        for causa in Causa:
            valores = [
                m.b_por_causa[causa.value] for m in ms if causa.value in m.b_por_causa
            ]
            if not valores:
                continue
            en_cuadros = [
                float(m.b_cuadros_por_causa[causa.value])
                for m in ms
                if causa.value in m.b_cuadros_por_causa
            ]
            filas.append(
                [
                    nombre,
                    causa.value,
                    str(len(valores)),
                    *_q(cuantiles(valores, qs)),
                    *_q(cuantiles(en_cuadros, qs), 0),
                    nominal.get(causa, "—"),
                ]
            )
        limitados = sum(m.b_limitados_por_computo for m in ms)
        total = sum(m.b_cuadros for m in ms)
        filas.append(
            [
                nombre,
                "limitados por cómputo",
                str(total),
                f"{100 * limitados / total:.0f} %" if total else "—",
                *[""] * (2 * len(qs) - 1),
                "lectura < fast_read_fraction × intervalo",
            ]
        )
    cabeceras = [
        "clase",
        "causa",
        "n",
        *[f"ms {c}" for c in cab_q],
        *[f"cuadros {c}" for c in cab_q],
        "nominal",
    ]
    return [
        "## 2. Espera por diseño (B), por causa",
        "",
        "Valor esperado de B en dinámicas: "
        f"{espera_dinamica_esperada_ms(config, fps):.0f} ms "
        "(`motion_confirm_low_ms` + retraso de la ventana de cierre, a la tasa "
        "medida).",
        "",
        _tabla(cabeceras, filas),
        "",
    ]


def _seccion_etapas(
    cuadros: AbcSequence[CuadroMedido], qs: AbcSequence[float], cab_q: AbcSequence[str]
) -> list[str]:
    por_clase = _etapas_por_clase(cuadros)
    filas: list[list[str]] = []
    for etapa in (*ETAPAS_DEL_BUCLE, *SUBETAPAS):
        fila = [("  " if etapa in SUBETAPAS else "") + etapa]
        for nombre, _ in _CLASES:
            fila += _q(cuantiles(por_clase[nombre].get(etapa, []), qs), 2)
        filas.append(fila)
    return [
        "## 3. Cómputo por etapa, por cuadro (ms)",
        "",
        "Las subetapas (sangradas) están dentro de `segmentacion`; `maquina` es el "
        "residuo e incluye el consumo de eventos de la demo.",
        "",
        _tabla(["etapa", *[f"{n} {c}" for n, _ in _CLASES for c in cab_q]], filas),
        "",
    ]


def _seccion_clasificacion(
    desglose: Desglose,
    llamadas: AbcSequence[LlamadaClasificacion],
    qs: AbcSequence[float],
    cab_q: AbcSequence[str],
) -> list[str]:
    knn = [ll.ms for ll in llamadas if ll.origen == WindowOrigin.STABLE.value]
    dtw = [ll for ll in llamadas if ll.origen == WindowOrigin.DYNAMIC.value]
    por_letra = [float(m.llamadas_knn) for m in desglose.muestras if not m.dinamica]
    plantillas = [float(ll.plantillas) for ll in dtw]
    filas = [
        ["kNN: ms por llamada", str(len(knn)), *_q(cuantiles(knn, qs), 2)],
        [
            "kNN: llamadas por letra",
            str(len(por_letra)),
            *_q(cuantiles(por_letra, qs), 0),
        ],
        [
            "DTW: ms por trazo",
            str(len(dtw)),
            *_q(cuantiles([ll.ms for ll in dtw], qs), 2),
        ],
        [
            "DTW: plantillas comparadas",
            str(len(dtw)),
            *_q(cuantiles(plantillas, qs), 0),
        ],
    ]
    return [
        "## 4. Clasificación",
        "",
        _tabla(["medida", "n", *cab_q], filas),
        "",
    ]


def _seccion_edad(
    edad: EdadCuadros, qs: AbcSequence[float], cab_q: AbcSequence[str]
) -> list[str]:
    lineas = ["## 5. Edad del cuadro y búfer", ""]
    if edad.medible and edad.intervalo_driver_ms is not None:
        bufer = [float(b) for b in edad.bufer]
        filas = [
            [
                "edad (exceso sobre el más fresco, ms)",
                str(len(edad.edades_ms)),
                *_q(cuantiles(edad.edades_ms, qs)),
                f"{max(edad.edades_ms):.1f}",
            ],
            [
                "búfer efectivo (cuadros)",
                str(len(bufer)),
                *_q(cuantiles(bufer, qs), 0),
                str(max(edad.bufer)),
            ],
        ]
        lineas += [
            _tabla(["medida", "n", *cab_q, "máx"], filas),
            "",
            f"Intervalo del driver: {edad.intervalo_driver_ms:.1f} ms.",
        ]
    else:
        lineas.append(
            "Edad: no medible (el driver no dio marcas de tiempo que avancen)."
        )
    if edad.lecturas_en_cola is not None:
        lineas.append(
            "Lecturas que encontraron el cuadro ya en cola: "
            f"{100 * edad.lecturas_en_cola:.0f} %."
        )
    lineas.append("")
    return lineas


def _tabla(cabeceras: AbcSequence[str], filas: AbcSequence[AbcSequence[str]]) -> str:
    lineas = ["| " + " | ".join(cabeceras) + " |", "|" + "---|" * len(cabeceras)]
    lineas += ["| " + " | ".join(fila) + " |" for fila in filas]
    return "\n".join(lineas)


def _nominales(config: Config, fps: float) -> dict[Causa, str]:
    s = config.segmentation
    u = FrameThresholds.from_config(config, fps)
    return {
        Causa.ESTABILIDAD: f"{s.stable_ms:.0f} ms ({u.stable_frames} c)",
        Causa.COOLDOWN_RECHAZO: (
            f"{s.reject_cooldown_ms:.0f} ms ({u.reject_cooldown_frames} c)"
        ),
        Causa.REPOSO_DE_CIERRE: f"{espera_dinamica_esperada_ms(config, fps):.0f} ms",
        Causa.ACUMULACION: f"hasta {u.buffer_size - 1} c de ventana",
    }


def _etapas_por_clase(
    cuadros: AbcSequence[CuadroMedido],
) -> dict[str, dict[str, list[float]]]:
    """Las duraciones de cada etapa en cuadros de peticiones estáticas o dinámicas."""
    salida: dict[str, dict[str, list[float]]] = {n: {} for n, _ in _CLASES}
    for c in cuadros:
        if c.prompt is None:
            continue
        clase = "dinámicas" if c.prompt in _DINAMICAS else "estáticas"
        for etapa, ms in c.etapas().items():
            salida[clase].setdefault(etapa, []).append(ms)
    return salida


# --------------------------------------------------------------------------- #
# Escalado del DTW (spec §5)
# --------------------------------------------------------------------------- #


def ajuste_lineal(
    xs: AbcSequence[float], ys: AbcSequence[float]
) -> tuple[float, float, float | None]:
    """Mínimos cuadrados `y = a + b·x`; R² `None` si x o y no varían."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0.0:
        return my, 0.0, None
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sxx
    a = my - b * mx
    syy = sum((y - my) ** 2 for y in ys)
    if syy == 0.0:
        return a, b, None
    residuo = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys, strict=True))
    return a, b, 1.0 - residuo / syy


@dataclass(frozen=True, slots=True)
class PuntoEscalado:
    plantillas: int
    ms: Cuantiles


@dataclass(frozen=True, slots=True)
class Escalado:
    """El costo del DTW según cuántas plantillas compara (spec §5)."""

    extraccion_ms: Cuantiles
    comparacion_ms: Cuantiles
    puntos: tuple[PuntoEscalado, ...]
    a_ms: float
    b_ms: float
    r2: float | None
    #: Mediana, sobre las consultas, de las plantillas de hoy y de todas.
    actuales: int
    todas: int
    consultas: int


def medir_escalado(
    muestras: AbcSequence[Sample], config: Config, reloj: Callable[[], float]
) -> Escalado | None:
    """Cuánto tarda un trazo contra N plantillas, para N de hoy a todas.

    Cada consulta se compara solo contra muestras de **otras** personas, como
    en leave-one-signer-out: contra sí misma la distancia es cero y el tiempo
    no cambia, pero el número de plantillas sí sería el de otro corpus.
    """
    lat = config.latency
    qs = lat.percentiles
    band = config.dtw.band_radius

    filas: list[tuple[Sample, Rows]] = []
    extraccion: list[float] = []
    for muestra in sorted(
        muestras, key=lambda s: (s.signer_id, s.label, s.session_id, s.timestamp)
    ):
        inicio = reloj()
        rows = dynamic_rows(muestra.sequence, config)
        extraccion.append((reloj() - inicio) * 1000.0)
        if rows is not None:
            filas.append((muestra, rows))
    if not filas:
        return None

    salto = max(1, len(filas) // lat.scaling_queries)
    consultas = filas[::salto][: lat.scaling_queries]
    actuales_por_persona: dict[str, tuple[Template, ...]] = {}
    observaciones: dict[int, list[float]] = {}
    comparaciones: list[float] = []
    actuales: list[int] = []
    todas: list[int] = []
    for consulta, rows in consultas:
        otras = [(s, r) for s, r in filas if s.signer_id != consulta.signer_id]
        if not otras:
            continue
        pozo = tuple(Template(s.label, s.signer_id, r) for s, r in otras)
        if consulta.signer_id not in actuales_por_persona:
            modelo = DynamicDtwClassifier(config=config)
            modelo.fit([s for s, _ in otras])
            actuales_por_persona[consulta.signer_id] = modelo.templates
        hoy = actuales_por_persona[consulta.signer_id]
        actuales.append(len(hoy))
        todas.append(len(pozo))
        tamanos = {min(n, len(pozo)) for n in lat.scaling_sizes} | {len(pozo)}
        juegos = {n: pozo[:n] for n in tamanos} | {len(hoy): hoy}
        for n, plantillas in juegos.items():
            for _ in range(lat.scaling_repeats):
                inicio = reloj()
                label_distances(rows, plantillas, band)
                observaciones.setdefault(n, []).append((reloj() - inicio) * 1000.0)
        for plantilla in pozo[: max(lat.scaling_sizes)]:
            inicio = reloj()
            dtw_distance(rows, plantilla.rows, band)
            comparaciones.append((reloj() - inicio) * 1000.0)
    if not observaciones:
        return None

    xs = [float(n) for n, v in observaciones.items() for _ in v]
    ys = [y for v in observaciones.values() for y in v]
    a, b, r2 = ajuste_lineal(xs, ys)
    return Escalado(
        extraccion_ms=cuantiles(extraccion, qs),
        comparacion_ms=cuantiles(comparaciones, qs),
        puntos=tuple(
            PuntoEscalado(n, cuantiles(v, qs)) for n, v in sorted(observaciones.items())
        ),
        a_ms=a,
        b_ms=b,
        r2=r2,
        actuales=round(percentil([float(x) for x in actuales], 0.5)),
        todas=round(percentil([float(x) for x in todas], 0.5)),
        consultas=len(actuales),
    )


def render_escalado(escalado: Escalado, cab_q: AbcSequence[str]) -> list[str]:
    def proyeccion(n: int) -> str:
        return f"{escalado.a_ms + escalado.b_ms * n:.1f}"

    r2 = "—" if escalado.r2 is None else f"{escalado.r2:.3f}"
    medidas = [
        [
            "extracción + remuestreo (ms)",
            str(escalado.extraccion_ms.n),
            *_q(escalado.extraccion_ms, 2),
        ],
        [
            "una comparación DTW (ms)",
            str(escalado.comparacion_ms.n),
            *_q(escalado.comparacion_ms, 3),
        ],
    ]
    puntos = [[str(p.plantillas), str(p.ms.n), *_q(p.ms, 2)] for p in escalado.puntos]
    return [
        f"{escalado.consultas} consultas, cada una contra las muestras de las otras "
        f"personas. Plantillas de hoy (mediana): {escalado.actuales}; todas: "
        f"{escalado.todas}.",
        "",
        _tabla(["medida", "n", *cab_q], medidas),
        "",
        _tabla(["plantillas", "n", *[f"ms {c}" for c in cab_q]], puntos),
        "",
        f"Ajuste: t = {escalado.a_ms:.2f} + {escalado.b_ms:.4f} · N ms (R² {r2}). "
        f"Proyección: {proyeccion(escalado.actuales)} ms con las de hoy, "
        f"{proyeccion(escalado.todas)} ms con todas, "
        f"{proyeccion(2 * escalado.todas)} ms con el doble de dataset y "
        f"{proyeccion(5 * escalado.todas)} ms con cinco veces.",
        "",
        "Es Python. En el navegador cambia la constante, no la pendiente: "
        "O(N · T_ref · (2r+1) · 45).",
    ]
