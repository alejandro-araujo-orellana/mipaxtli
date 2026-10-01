"""`lsm-demo latencia`: el bucle en vivo con cámara, detector y OpenCV falsos."""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import pytest

from lsm.cli.demo import _build_parser
from lsm.cli.latencia import PedidoLatencia, sesion_pedida
from lsm.config import Config
from lsm.synthetic import canonical_hand, to_frame, translated
from lsm.types import (
    FrameSlot,
    Handedness,
    InvalidFrame,
    InvalidReason,
    Prediction,
    RawFrame,
    Sequence,
)

CONFIG = Config()
SIN_MANO = InvalidFrame(reason=InvalidReason.NO_HAND)


def _args(*argv: str) -> argparse.Namespace:
    return _build_parser().parse_args(list(argv))


def test_las_letras_por_defecto_salen_de_la_configuracion() -> None:
    pedido = sesion_pedida(_args("latencia", "--sin-escalado"), CONFIG)

    assert isinstance(pedido, PedidoLatencia)
    assert pedido.guiada.letters == CONFIG.latency.letters
    assert pedido.guiada.repetitions == CONFIG.latency.repetitions
    assert pedido.guiada.rest_poses == ()
    assert not pedido.escalado


@pytest.mark.parametrize(
    "argv",
    [("latencia", "--letras", "A,CH"), ("latencia", "--repeticiones", "0")],
)
def test_lo_absurdo_se_rechaza(argv: tuple[str, ...]) -> None:
    assert isinstance(sesion_pedida(_args(*argv), CONFIG), str)


def test_sin_dataset_el_escalado_se_omite_con_motivo(tmp_path: Path) -> None:
    from lsm.cli.latencia import _escalado

    pedido = sesion_pedida(_args("latencia", "--raiz", str(tmp_path)), CONFIG)
    assert isinstance(pedido, PedidoLatencia)

    resultado = _escalado(CONFIG, pedido)

    assert isinstance(resultado, str)
    assert resultado.startswith("omitido")


def _mano(x: float) -> RawFrame:
    return to_frame(
        translated(canonical_hand(), x, 400.0),
        width=1280,
        height=720,
        handedness=Handedness.RIGHT,
    )


class _CamaraFalsa:
    """Un cuadro cada 40 ms de reloj, con marca del driver."""

    def __init__(self) -> None:
        self.reloj = 0.0
        self.leidos = 0

    def __enter__(self) -> _CamaraFalsa:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self) -> object:
        from lsm.io.camera import CameraFrame

        self.leidos += 1
        self.reloj += 0.040
        return CameraFrame(
            bgr=None,
            rgb=None,
            width=1280,
            height=720,
            mean_luminance=0.3,
            thumbnail=bytes([self.leidos % 250] * 16),
            driver_timestamp_ms=1000.0 + 40.0 * self.leidos,
        )

    def backend_name(self) -> str:
        return "FALSA"

    def reported_buffer_size(self) -> float | None:
        return None


class _DetectorFalso:
    def __init__(self, slots: list[FrameSlot]) -> None:
        self.slots = slots
        self.timestamp_ms = 0

    def __enter__(self) -> _DetectorFalso:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def detect(self, image: object) -> FrameSlot:  # noqa: ARG002
        self.timestamp_ms += 40
        return self.slots.pop(0) if self.slots else SIN_MANO


class _KnnFalso:
    def predict(self, sequence: Sequence) -> Prediction:  # noqa: ARG002
        return Prediction(label="A", confidence=0.95)


def _sesion_falsa(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *extra: str) -> int:
    """Una sesión en vivo de una A con cámara, detector y OpenCV falsos."""
    import lsm.cli.demo as demo
    import lsm.cli.latencia as latencia
    import lsm.io.camera as camera_io
    import lsm.io.preview as preview
    from lsm.classifiers.registry import ClassifierRegistry

    calentamiento = CONFIG.telemetry.fps_window_frames
    slots: list[FrameSlot] = [
        *([_mano(400.0)] * calentamiento),
        *[_mano(300.0 + 25.0 * i) for i in range(10)],
        *([_mano(550.0)] * 40),
    ]
    descartados = CONFIG.telemetry.warmup_discard_frames
    teclas = [255] * (descartados + len(slots) - 1) + [ord("q")]
    cv2_falso = types.SimpleNamespace(
        flip=lambda imagen, _eje: imagen,
        imshow=lambda *_a: None,
        waitKey=lambda _ms: teclas.pop(0) if teclas else ord("q"),
        destroyAllWindows=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "cv2", cv2_falso)
    monkeypatch.setattr(preview, "draw_demo_hud", lambda *_a: None)
    monkeypatch.setattr(preview, "draw_landmarks", lambda *_a, **_k: None)
    camara = _CamaraFalsa()
    monkeypatch.setattr(camera_io.Camera, "from_config", lambda *_a, **_k: camara)
    reloj = types.SimpleNamespace(perf_counter=lambda: camara.reloj)
    monkeypatch.setattr(demo, "time", reloj)
    monkeypatch.setattr(latencia, "time", reloj)
    detector = _DetectorFalso(slots)
    monkeypatch.setattr(latencia, "build_detector", lambda _c, **_k: detector)

    pedido = sesion_pedida(
        _args(
            "latencia",
            "--letras",
            "A",
            "--repeticiones",
            "1",
            "--salida",
            str(tmp_path / "latencia.md"),
            "--crudos",
            str(tmp_path / "crudos"),
            *extra,
        ),
        CONFIG,
    )
    assert isinstance(pedido, PedidoLatencia)

    return latencia.sesion_en_vivo(
        CONFIG,
        ClassifierRegistry(static=_KnnFalso()),  # type: ignore[arg-type]
        pedido,
        mano=Handedness.RIGHT,
    )


def test_una_sesion_en_vivo_escribe_reporte_y_crudos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codigo = _sesion_falsa(tmp_path, monkeypatch, "--sin-escalado")

    assert codigo == 0
    texto = (tmp_path / "latencia.md").read_text(encoding="utf-8")
    assert "## 1. Total" in texto
    assert "| estáticas | 1 |" in texto
    assert "omitido: --sin-escalado" in texto
    (carpeta,) = (tmp_path / "crudos").iterdir()
    cuadros = [
        json.loads(x)
        for x in (carpeta / "cuadros.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert cuadros[0]["driver_ms"] is not None
    assert (carpeta / "eventos.jsonl").exists()
    assert (carpeta / "llamadas.jsonl").exists()
    # Las muestras, para recalcular el reporte sin repetir la sesión.
    (muestra,) = (carpeta / "muestras.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(muestra)["prompt"] == "A"


@pytest.mark.parametrize(
    "falla", [RuntimeError("muestra corrupta"), KeyboardInterrupt()]
)
def test_si_el_benchmark_falla_la_sesion_ya_esta_escrita(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, falla: BaseException
) -> None:
    """La revisión final: el benchmark corría antes de escribir nada, y una
    muestra corrupta o un Ctrl+C perdían la sesión en vivo entera."""
    import lsm.cli.latencia as latencia

    def revienta(*_a: object) -> object:
        raise falla

    monkeypatch.setattr(latencia, "_escalado", revienta)

    codigo = _sesion_falsa(tmp_path, monkeypatch)

    assert codigo == 0
    texto = (tmp_path / "latencia.md").read_text(encoding="utf-8")
    assert "| estáticas | 1 |" in texto
    assert "el benchmark no terminó" in texto
    (carpeta,) = (tmp_path / "crudos").iterdir()
    assert (carpeta / "cuadros.jsonl").exists()
