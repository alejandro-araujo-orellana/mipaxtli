"""El desglose de la latencia percibida (`lsm.latency`, ADR 0036).

Sin cámara: cuadros y eventos guionizados, y la máquina de estados real sobre
secuencias sintéticas cuando lo que se prueba es su tiempo.
"""

from __future__ import annotations

import pytest

from lsm.latency import (
    CuadroMedido,
    EventoMedido,
    TipoEvento,
    evento_medido,
    medir_edad,
)
from lsm.segmentation import LetterEmitted, State, StateChanged
from lsm.synthetic import canonical_hand, to_frame, translated
from lsm.types import Prediction, Sequence, WindowOrigin

FPS = 30.0
PASO = 1000.0 / FPS


def cuadro(
    i: int,
    *,
    paso: float = PASO,
    lectura: float = 1.0,
    driver: float | None = None,
    velocidad: float | None = None,
    prompt: str | None = "A",
    repeticion: int | None = 1,
    sub: dict[str, float] | None = None,
) -> CuadroMedido:
    """Un cuadro con marcas uniformes: cada etapa dura 1 ms tras la lectura."""
    inicio = i * paso
    recibido = inicio + lectura
    return CuadroMedido(
        indice=i,
        inicio_ms=inicio,
        recibido_ms=recibido,
        deteccion_fin_ms=recibido + 1.0,
        registro_fin_ms=recibido + 2.0,
        dibujo_fin_ms=recibido + 3.0,
        presentacion_fin_ms=recibido + 4.0,
        segmentacion_fin_ms=(i + 1) * paso,
        driver_ms=driver,
        sub_ms=sub or {},
        velocidad_ventana=velocidad,
        prompt=prompt,
        repeticion=repeticion,
    )


def test_las_etapas_de_un_cuadro_suman_el_bucle_exacto() -> None:
    c = cuadro(3, sub={"features": 2.0, "clasificacion": 1.5})

    etapas = c.etapas()

    bucle = sum(
        etapas[e]
        for e in (
            "camara",
            "deteccion",
            "registro",
            "dibujo",
            "presentacion",
            "segmentacion",
        )
    )
    assert bucle == pytest.approx(PASO)
    assert etapas["maquina"] == pytest.approx(etapas["segmentacion"] - 3.5)
    assert etapas["features"] == 2.0


def test_el_ultimo_cuadro_no_tiene_segmentacion() -> None:
    c = CuadroMedido(
        indice=0,
        inicio_ms=0.0,
        recibido_ms=1.0,
        deteccion_fin_ms=2.0,
        registro_fin_ms=3.0,
        dibujo_fin_ms=4.0,
        presentacion_fin_ms=5.0,
        segmentacion_fin_ms=None,
    )

    assert "segmentacion" not in c.etapas()
    assert "maquina" not in c.etapas()


def test_los_eventos_se_reducen_a_lo_que_el_desglose_necesita() -> None:
    mano = to_frame(translated(canonical_hand(), 400.0, 300.0), width=1280, height=720)
    ventana = Sequence(frames=(mano, mano, mano))
    emision = LetterEmitted(
        frame_index=7,
        prediction=Prediction(label="J", confidence=0.9),
        window=ventana,
        origin=WindowOrigin.DYNAMIC,
    )

    medido = evento_medido(emision, visto_en=9)
    cambio = evento_medido(
        StateChanged(frame_index=7, previous=State.STABLE, current=State.TRACKING),
        visto_en=7,
    )

    assert medido == EventoMedido(
        tipo=TipoEvento.LETTER_EMITTED,
        cuadro=7,
        visto_en=9,
        etiqueta="J",
        origen="DYNAMIC",
        largo_ventana=3,
    )
    assert cambio is not None
    assert (cambio.anterior, cambio.actual) == ("STABLE", "TRACKING")


def test_la_edad_es_el_exceso_sobre_el_cuadro_mas_fresco() -> None:
    # El driver entrega cada 40 ms; el bucle recibe los cuadros 0-2 al instante
    # y los 3-5 con 80 ms de retraso (dos cuadros en cola).
    cuadros = [cuadro(i, paso=40.0, driver=1000.0 + 40.0 * i) for i in range(3)] + [
        CuadroMedido(
            indice=i,
            inicio_ms=40.0 * i + 80.0,
            recibido_ms=40.0 * i + 81.0,
            deteccion_fin_ms=40.0 * i + 82.0,
            registro_fin_ms=40.0 * i + 83.0,
            dibujo_fin_ms=40.0 * i + 84.0,
            presentacion_fin_ms=40.0 * i + 85.0,
            segmentacion_fin_ms=40.0 * (i + 1) + 80.0,
            driver_ms=1000.0 + 40.0 * i,
        )
        for i in range(3, 6)
    ]

    edad = medir_edad(cuadros, fast_read_fraction=0.25)

    assert edad.medible
    assert edad.intervalo_driver_ms == pytest.approx(40.0)
    assert edad.edades_ms == pytest.approx((0.0, 0.0, 0.0, 80.0, 80.0, 80.0))
    assert edad.bufer == (0, 0, 0, 2, 2, 2)
    assert edad.por_cuadro[4] == pytest.approx(80.0)


def test_sin_marca_del_driver_la_edad_no_es_medible_y_queda_el_respaldo() -> None:
    # Lecturas de 0.5 ms en un bucle de 33 ms: todas encontraron el cuadro en cola.
    cuadros = [cuadro(i, lectura=0.5, driver=None) for i in range(6)]

    edad = medir_edad(cuadros, fast_read_fraction=0.25)

    assert not edad.medible
    assert edad.edades_ms == ()
    assert edad.por_cuadro == {}
    assert edad.lecturas_en_cola == pytest.approx(1.0)


def test_una_marca_que_no_avanza_se_descarta() -> None:
    cuadros = [cuadro(i, driver=500.0) for i in range(4)]

    assert not medir_edad(cuadros, fast_read_fraction=0.25).medible
