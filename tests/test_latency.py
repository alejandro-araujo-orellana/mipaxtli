"""El desglose de la latencia percibida (`lsm.latency`, ADR 0036).

Sin cámara: cuadros y eventos guionizados, y la máquina de estados real sobre
secuencias sintéticas cuando lo que se prueba es su tiempo.
"""

from __future__ import annotations

import itertools

import pytest

from lsm.config import Config
from lsm.latency import (
    Causa,
    CuadroMedido,
    EdadCuadros,
    EventoMedido,
    LlamadaClasificacion,
    TipoEvento,
    ajuste_lineal,
    avisos,
    cuantiles,
    desglosar,
    espera_dinamica_esperada_ms,
    evento_medido,
    medir_edad,
    medir_escalado,
    render_escalado,
    render_reporte,
    repeticiones,
)
from lsm.segmentation import (
    LetterEmitted,
    RejectionReason,
    State,
    StateChanged,
    frames_from_ms,
    run_segmentation,
)
from lsm.synthetic import (
    canonical_hand,
    synthetic_dynamic_samples,
    to_frame,
    translated,
)
from lsm.tracking_diagnostics import velocity_between
from lsm.types import Prediction, RawFrame, Sequence, WindowOrigin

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


# --------------------------------------------------------------------------- #
# Fin de seña y reparto A/B/C/D
# --------------------------------------------------------------------------- #


def _ms(cuadros: int) -> float:
    return cuadros * 1000.0 / FPS


def _config(*, ventana: int = 1, cierre: int = 1) -> Config:
    """Umbrales apretados a 30 fps, como los de `tests/test_segmentation.py`."""
    return Config.model_validate(
        {
            "plausibility": {"enabled": False},
            "smoothing": {"enabled": False},
            "segmentation": {
                "buffer_ms": _ms(6),
                "stable_ms": _ms(2),
                "emit_cooldown_ms": _ms(3),
                "reject_cooldown_ms": _ms(2),
                "missing_to_idle_ms": _ms(2),
                "tracking_max_gap_ms": 0.0,
                "stable_max_gap_ms": 0.0,
                "min_confidence": 0.6,
                "high_confidence": 0.9,
                "velocity_threshold_per_s": 0.02 * FPS,
                "motion_threshold_per_s": 0.025 * FPS,
                "velocity_window_ms": _ms(ventana),
                "closing_window_ms": _ms(cierre),
                "motion_min_ms": _ms(4),
                "motion_confirm_low_ms": _ms(4),
                "motion_max_ms": _ms(30),
            },
        }
    )


SIN_EDAD = EdadCuadros((), (), None, None, False, {})


def _mano(x: float, y: float = 300.0) -> RawFrame:
    return to_frame(translated(canonical_hand(), x, y), width=1280, height=720)


def _velocidades(flujo: list[RawFrame], config: Config) -> list[float | None]:
    """La velocidad de ventana por segundo, como la del diagnóstico §5.1."""
    v = frames_from_ms(config.segmentation.velocity_window_ms, FPS)
    salida: list[float | None] = []
    for i, frame in enumerate(flujo):
        d = velocity_between(flujo[i - v], frame, config) if i >= v else None
        salida.append(None if d is None else d * FPS / v)
    return salida


def _dinamica_guionizada(
    config: Config, paso_px: float
) -> tuple[list[CuadroMedido], list[EventoMedido]]:
    """Un trazo de 8 cuadros que para en seco, y la mano quieta 14 más."""
    trazo = [_mano(400.0 + paso_px * k) for k in range(9)]
    flujo = [*trazo, *([trazo[-1]] * 14)]
    velocidades = _velocidades(flujo, config)
    cuadros = [
        cuadro(i, velocidad=velocidades[i], prompt="J") for i in range(len(flujo))
    ]

    def clasifica(_s: Sequence, origen: WindowOrigin) -> Prediction:
        etiqueta = "J" if origen is WindowOrigin.DYNAMIC else "I"
        return Prediction(label=etiqueta, confidence=0.95)

    eventos = [
        m
        for e in run_segmentation(iter(flujo), config, clasifica, fps=FPS)
        if (m := evento_medido(e, visto_en=e.frame_index)) is not None
    ]
    return cuadros, eventos


@pytest.mark.parametrize(
    ("ventana", "cierre", "paso_px"),
    [(1, 3, 10.0), (3, 5, 20.0)],
    ids=["ventana-1", "ventana-100ms-cierre-150ms"],
)
def test_b_de_una_dinamica_es_el_reposo_de_cierre_mas_la_ventana_de_cierre(
    ventana: int, cierre: int, paso_px: float
) -> None:
    """El encargo: B = motion_confirm_low_ms + lo que tarda en cerrar la
    ventana de cierre, contado desde el último cuadro en movimiento (§5.1)."""
    config = _config(ventana=ventana, cierre=cierre)
    cuadros, eventos = _dinamica_guionizada(config, paso_px)

    desglose = desglosar(cuadros, eventos, [], SIN_EDAD, config, FPS)

    (muestra,) = desglose.muestras
    esperado = espera_dinamica_esperada_ms(config, FPS)
    assert esperado == pytest.approx(_ms(4 + cierre - ventana))
    assert muestra.dinamica
    assert muestra.fin == 8 + (ventana - 1)  # el último cuadro en movimiento
    assert muestra.b_ms == pytest.approx(esperado)
    assert muestra.b_por_causa == pytest.approx(
        {Causa.REPOSO_DE_CIERRE.value: esperado}
    )


def test_la_espera_esperada_con_la_configuracion_de_produccion() -> None:
    config = Config.model_validate(
        {
            "segmentation": {
                "motion_confirm_low_ms": 667.0,
                "closing_window_ms": 150.0,
                "velocity_window_ms": 100.0,
            }
        }
    )

    # A 25 fps: 17 + 4 - 3 = 18 cuadros de 40 ms.
    assert espera_dinamica_esperada_ms(config, 25.0) == pytest.approx(720.0)


def test_b_de_una_estatica_se_reparte_entre_estabilidad_acumulacion_y_cooldown() -> (
    None
):
    config = _config()
    cuadros = [cuadro(i, paso=40.0) for i in range(20)]
    eventos = [
        EventoMedido(TipoEvento.WINDOW_STABLE, cuadro=10, visto_en=10, largo_ventana=3),
        EventoMedido(
            TipoEvento.EVIDENCE_ACCUMULATED,
            cuadro=11,
            visto_en=11,
            etiqueta="A",
            largo_ventana=4,
        ),
        EventoMedido(
            TipoEvento.EVIDENCE_ACCUMULATED,
            cuadro=12,
            visto_en=12,
            etiqueta="A",
            largo_ventana=5,
        ),
        EventoMedido(
            TipoEvento.WINDOW_REJECTED,
            cuadro=13,
            visto_en=13,
            motivo=RejectionReason.LOW_CONFIDENCE.value,
        ),
        # Recortada en T_max: su largo NO dice dónde llegó la mano.
        EventoMedido(
            TipoEvento.LETTER_EMITTED,
            cuadro=16,
            visto_en=16,
            etiqueta="A",
            origen="STABLE",
            largo_ventana=5,
        ),
    ]

    (muestra,) = desglosar(cuadros, eventos, [], SIN_EDAD, config, FPS).muestras

    # WindowStable 10 con ventana de 3 (8, 9, 10): la mano llegó en el 7, el
    # cuadro anterior a la ventana (`_stable_window` lo deja fuera).
    assert muestra.fin == 7
    assert not muestra.dinamica
    assert muestra.b_ms == pytest.approx(9 * 40.0)
    assert muestra.b_por_causa == pytest.approx(
        {
            Causa.ESTABILIDAD.value: 120.0,  # cuadros 8, 9 y 10
            Causa.ACUMULACION.value: 80.0,  # 11 y 12
            Causa.COOLDOWN_RECHAZO.value: 160.0,  # 13, 14, 15 y el 16 que lo sigue
        }
    )
    assert muestra.b_cuadros_por_causa[Causa.COOLDOWN_RECHAZO.value] == 4


def _emision_estatica(cuadro_: int, visto_en: int) -> list[EventoMedido]:
    return [
        EventoMedido(
            TipoEvento.WINDOW_STABLE, cuadro=cuadro_, visto_en=cuadro_, largo_ventana=2
        ),
        EventoMedido(
            TipoEvento.LETTER_EMITTED,
            cuadro=cuadro_,
            visto_en=visto_en,
            etiqueta="A",
            origen="STABLE",
            largo_ventana=2,
        ),
    ]


def test_un_hueco_sostenido_alarga_b_hasta_el_cuadro_en_que_se_vio() -> None:
    config = _config()
    cuadros = [cuadro(i, paso=40.0) for i in range(20)]

    (muestra,) = desglosar(
        cuadros, _emision_estatica(10, 12), [], SIN_EDAD, config, FPS
    ).muestras

    assert muestra.visto_en == 12
    assert muestra.b_por_causa[Causa.HUECO_SOSTENIDO.value] == pytest.approx(80.0)
    assert muestra.b_ms == pytest.approx((12 - 8) * 40.0)


def test_la_estabilidad_de_una_estatica_dura_lo_que_dice_stable_ms() -> None:
    """La revisión final: con la llegada dentro de la ventana, la estabilidad
    medía un cuadro menos que su nominal y B estática salía corta."""
    config = _config()
    cuadros = [cuadro(i, paso=40.0) for i in range(20)]
    estables = frames_from_ms(config.segmentation.stable_ms, FPS)

    (muestra,) = desglosar(
        cuadros, _emision_estatica(10, 10), [], SIN_EDAD, config, FPS
    ).muestras

    assert muestra.b_cuadros_por_causa == {Causa.ESTABILIDAD.value: estables}


def test_a_mas_b_mas_c_mas_d_es_el_total_exacto() -> None:
    config = _config()
    cuadros = [cuadro(i, paso=40.0) for i in range(20)]
    edad = EdadCuadros((5.0,), (0,), 40.0, None, True, {8: 5.0})
    llamadas = [
        LlamadaClasificacion(visto_en=10, origen="STABLE", ms=0.4, plantillas=0)
    ]

    (m,) = desglosar(
        cuadros, _emision_estatica(10, 10), llamadas, edad, config, FPS
    ).muestras

    fin_seg = cuadros[10].segmentacion_fin_ms
    assert fin_seg is not None
    assert m.a_ms == 5.0
    assert m.a_medida
    assert m.total_ms == pytest.approx(
        cuadros[11].presentacion_fin_ms - cuadros[8].recibido_ms + 5.0
    )
    assert m.c_ms == pytest.approx(fin_seg - cuadros[10].recibido_ms)
    assert m.d_ms == pytest.approx(
        cuadros[11].presentacion_fin_ms - cuadros[11].inicio_ms
    )
    assert m.llamadas_knn == 1


def test_repeticiones_rehechas_cuentan_solo_el_ultimo_tramo() -> None:
    cuadros = [
        *(cuadro(i, prompt="A", repeticion=1) for i in range(0, 3)),
        *(cuadro(i, prompt="A", repeticion=2) for i in range(3, 5)),
        *(cuadro(i, prompt="A", repeticion=1) for i in range(5, 9)),
        *(cuadro(i, prompt=None, repeticion=None) for i in range(9, 10)),
    ]

    tramos = repeticiones(cuadros)

    assert [(t.prompt, t.repeticion, t.inicio, t.fin) for t in tramos] == [
        ("A", 2, 3, 5),
        ("A", 1, 5, 9),
    ]


def test_sin_letra_letra_equivocada_y_sesion_cortada() -> None:
    config = _config()
    cuadros = [
        *(cuadro(i, paso=40.0, prompt="A", repeticion=1) for i in range(0, 6)),
        *(cuadro(i, paso=40.0, prompt="A", repeticion=2) for i in range(6, 12)),
        *(cuadro(i, paso=40.0, prompt="A", repeticion=3) for i in range(12, 16)),
    ]
    eventos = [
        EventoMedido(TipoEvento.WINDOW_STABLE, cuadro=8, visto_en=8, largo_ventana=2),
        EventoMedido(
            TipoEvento.LETTER_EMITTED,
            cuadro=8,
            visto_en=8,
            etiqueta="S",
            origen="STABLE",
            largo_ventana=2,
        ),
        # Emitida en el último cuadro: no hay `e + 1` que la muestre.
        *_emision_estatica(15, 15),
    ]

    desglose = desglosar(cuadros, eventos, [], SIN_EDAD, config, FPS)

    assert desglose.muestras == ()
    assert desglose.sin_letra == (("A", 1), ("A", 2))
    assert desglose.erroneas == (("A", 2, "S"),)
    assert desglose.sin_fin == (("A", 3),)


# --------------------------------------------------------------------------- #
# Resumen y reporte
# --------------------------------------------------------------------------- #


def test_cuantiles_de_una_serie_vacia_dicen_n_cero() -> None:
    assert cuantiles([], (0.5, 0.9)).n == 0
    assert cuantiles([1.0, 3.0], (0.5,)).valores == (2.0,)


def test_el_reporte_trae_todas_las_secciones_y_n_cero_sin_dividir() -> None:
    config = _config()
    cuadros = [cuadro(i, paso=40.0, sub={"features": 0.5}) for i in range(20)]
    desglose = desglosar(cuadros, _emision_estatica(10, 10), [], SIN_EDAD, config, FPS)

    texto = render_reporte(
        {"commit": "abc123", "fecha": "2026-09-30"},
        desglose,
        cuadros,
        [],
        SIN_EDAD,
        "omitido: --sin-escalado",
        config,
        FPS,
    )

    for titulo in (
        "## 1. Total",
        "## 2. Espera por diseño",
        "## 3. Cómputo por etapa",
        "## 4. Clasificación",
        "## 5. Edad del cuadro",
        "## 6. Escalado del DTW",
        "## 7. Lo que no se mide",
    ):
        assert titulo in texto
    assert "abc123" in texto
    assert "| estáticas | 1 |" in texto
    assert "| dinámicas | 0 | — |" in texto
    assert "omitido: --sin-escalado" in texto
    assert "no medible" in texto


def test_el_reporte_desglosa_c_y_d_del_cuadro_que_emite() -> None:
    """La revisión final: la §3 del reporte promedia todos los cuadros y ahí la
    clasificación del cuadro que emite se diluye; C y D van por emisión."""
    config = _config()
    cuadros = [
        cuadro(i, paso=40.0, sub={"clasificacion": 7.25} if i == 10 else {})
        for i in range(20)
    ]
    desglose = desglosar(cuadros, _emision_estatica(10, 10), [], SIN_EDAD, config, FPS)

    texto = render_reporte({}, desglose, cuadros, [], SIN_EDAD, None, config, FPS)

    assert "### C y D por etapa, en el cuadro que emite" in texto
    assert "| C ·   clasificacion | 7.25 | 7.25 | — | — |" in texto
    assert "| D · camara | 1.00 | 1.00 | — | — |" in texto


def test_avisa_si_b_de_dinamicas_se_aparta_del_valor_esperado() -> None:
    config = _config(ventana=1, cierre=3)
    cuadros, eventos = _dinamica_guionizada(config, 10.0)
    desglose = desglosar(cuadros, eventos, [], SIN_EDAD, config, FPS)

    def sobre_b(c: Config) -> list[str]:
        return [a for a in avisos(desglose, SIN_EDAD, c, FPS) if "B de dinámicas" in a]

    assert sobre_b(config) == []
    # Con otro cierre el esperado cambia 2 cuadros y la tolerancia es 1 ms.
    crudo = config.model_dump(mode="json")
    crudo["latency"]["dynamic_wait_tolerance_ms"] = 1.0
    crudo["segmentation"]["closing_window_ms"] = _ms(5)
    assert sobre_b(Config.model_validate(crudo))


# --------------------------------------------------------------------------- #
# Escalado del DTW
# --------------------------------------------------------------------------- #


def test_el_ajuste_lineal_recupera_la_recta_exacta() -> None:
    a, b, r2 = ajuste_lineal([1.0, 2.0, 4.0], [3.0, 5.0, 9.0])

    assert (a, b) == pytest.approx((1.0, 2.0))
    assert r2 == pytest.approx(1.0)


def test_el_ajuste_de_una_sola_x_no_tiene_pendiente() -> None:
    _, b, r2 = ajuste_lineal([3.0, 3.0], [1.0, 2.0])

    assert b == 0.0
    assert r2 is None


def test_el_escalado_compara_contra_otras_personas_y_cubre_todos_los_tamanos() -> None:
    muestras = synthetic_dynamic_samples(("J", "K", "Q"), signers=3, repetitions=3)
    config = Config.model_validate(
        {
            "dtw": {"templates_per_signer": 1},
            "latency": {
                "scaling_sizes": [1, 4],
                "scaling_queries": 3,
                "scaling_repeats": 1,
            },
        }
    )
    tic = itertools.count(0.0, 0.001)

    escalado = medir_escalado(muestras, config, reloj=lambda: next(tic))

    assert escalado is not None
    assert escalado.consultas == 3
    # Plantillas de las otras dos personas: 3 letras × 2 personas × 1 medoide.
    assert escalado.actuales == 6
    # Todas las muestras de las otras dos personas: 3 × 2 × 3.
    assert escalado.todas == 18
    assert {p.plantillas for p in escalado.puntos} == {1, 4, 6, 18}
    assert escalado.extraccion_ms.n == len(muestras)
    assert "Ajuste:" in "\n".join(render_escalado(escalado, ["p50", "p90"]))


def test_sin_muestras_no_hay_escalado() -> None:
    assert medir_escalado((), Config(), reloj=lambda: 0.0) is None
