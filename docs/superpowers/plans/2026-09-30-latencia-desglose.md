# Desglose de la latencia percibida — plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `lsm-demo latencia`, una sesión guiada que mide en vivo el desglose de
la latencia percibida (fin de seña → letra en pantalla) por etapa, separa
cómputo de espera por diseño, mide la edad del cuadro y el escalado del DTW, y
escribe `docs/latencia-desglose.md` con commit y configuración.

**Architecture:** una `Sonda` pura con reloj inyectado entra opcional en
`run_segmentation` y `filter_stream` (con `None`, eventos idénticos). El CLI
nuevo `cli/latencia.py` mueve el bucle en vivo guardando marcas absolutas por
cuadro; el módulo puro nuevo `latency.py` hace toda la aritmética: edad del
cuadro, fin de seña, atribución A/B/C/D, percentiles, benchmark del DTW y el
render del reporte.

**Tech Stack:** Python 3.12, Pydantic, pytest, mypy strict, ruff. OpenCV y
MediaPipe solo en `io/` (en los tests, falsos).

**Spec:** `docs/superpowers/specs/2026-09-30-latencia-desglose-design.md`

## Cómo correr los comandos

El `.venv` es de Linux. Desde Windows, cada comando va así (no hay `make` en WSL):

```
wsl -d Ubuntu -- bash -lc 'cd ~/mipaxtli && .venv/bin/python -m pytest -q tests/test_latency.py'
```

En los pasos se abrevia como `PY -m pytest ...`, con
`PY = wsl -d Ubuntu -- bash -lc 'cd ~/mipaxtli && .venv/bin/python'`. La
verificación completa (`make test`) es:

```
wsl -d Ubuntu -- bash -lc 'cd ~/mipaxtli && .venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/python -m mypy && .venv/bin/python -m pytest -q'
```

## Global Constraints

- Sin cambios de comportamiento: con `sonda=None` el flujo de eventos de `run_segmentation` es idéntico; `SEGMENTATION_SPEC_VERSION` (8) y `FEATURE_SPEC_VERSION` no cambian.
- `latency.py`, `telemetry.py`, `segmentation.py`, `plausibility.py` son código puro: sin OpenCV, MediaPipe, disco, cámara ni `time` (el reloj entra inyectado; lo pasa el CLI).
- Cero umbrales hardcodeados: `fast_read_fraction`, `dynamic_wait_tolerance_ms`, percentiles, letras, repeticiones y parámetros del benchmark viven en `config.yaml` → `latency:`, validados con Pydantic.
- Terminología: «deletreo manual», nunca «traductor de lengua de señas».
- Todo comando nuevo se documenta en `docs/COMO-PROBAR.md`.
- Commits terminan con `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Estilo: nombres y comentarios en español como el código vecino; docstrings que dicen el porqué.

## Review Focus

1. **Driver sin marca de tiempo** (MSMF puede devolver 0 en `CAP_PROP_POS_MSEC`): el reporte debe decir «no medible» y usar el respaldo de lecturas rápidas, nunca inventar edades. → test en Task 5.
2. **Sesión cortada con `q` justo tras una emisión** (no existe el cuadro `e+1`): la repetición va a «sin fin ubicable», sin excepción. → test en Task 6.
3. **Repetición rehecha con BACKSPACE**: cuenta solo el último tramo de esa (letra, repetición). → test en Task 6.
4. **Clase sin muestras** (p. ej. nadie hizo dinámicas): el reporte escribe `n = 0` y «—», sin dividir entre cero ni omitir la fila. → test en Task 7.
5. **Sin modelo dinámico o sin `data/raw`**: la sesión funciona; el escalado se omite con un motivo escrito en el reporte. → test en Task 9.

---

### Task 1: Sección `latency` de la configuración

**Files:**
- Modify: `src/lsm/config.py` (clase nueva antes de `class CaptureConfig`; campo en `class Config`)
- Modify: `config.yaml` (sección nueva al final)
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `LatencyConfig` con `letters: tuple[str, ...]`, `repetitions: int`,
  `percentiles: tuple[float, ...]`, `fast_read_fraction: float`,
  `dynamic_wait_tolerance_ms: float`, `scaling_repeats: int`,
  `scaling_sizes: tuple[int, ...]`, `scaling_queries: int`; `Config.latency`.

- [ ] **Step 1: Write the failing test** (al final de `tests/test_config.py`)

```python
def test_la_seccion_de_latencia_trae_valores_de_fabrica() -> None:
    latencia = Config().latency

    assert latencia.percentiles == (0.5, 0.9)
    assert "J" in latencia.letters and "A" in latencia.letters
    assert 0.0 < latencia.fast_read_fraction < 1.0
    assert latencia.repetitions >= 1


@pytest.mark.parametrize(
    "cambio",
    [
        {"percentiles": [0.5, 1.5]},
        {"percentiles": []},
        {"letters": ["A", "A"]},
        {"fast_read_fraction": 0.0},
        {"scaling_sizes": [0]},
    ],
)
def test_la_seccion_de_latencia_rechaza_lo_absurdo(cambio: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Config.model_validate({"latency": cambio})


def test_config_yaml_trae_la_seccion_de_latencia() -> None:
    config = load_config(REPO_ROOT / "config.yaml")

    assert config.latency.percentiles == (0.5, 0.9)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `PY -m pytest tests/test_config.py -q -k latencia`
Expected: FAIL con `AttributeError: 'Config' object has no attribute 'latency'`

- [ ] **Step 3: Write minimal implementation**

En `src/lsm/config.py`, antes de `class CaptureConfig(_Section):`:

```python
class LatencyConfig(_Section):
    """Desglose de la latencia percibida (`lsm-demo latencia`, ADR 0036).

    No decide nada en la tubería: solo cómo se mide y se reporta la sesión.
    """

    #: Letras de la sesión guiada por defecto: las dinámicas con plantilla (sin
    #: LL ni RR, cuya dirección está pendiente) y el mismo número de estáticas.
    letters: tuple[str, ...] = Field(
        default=("A", "B", "C", "E", "I", "O", "J", "K", "ENIE", "Q", "X", "Z"),
        min_length=1,
    )

    #: Repeticiones por letra en la sesión guiada.
    repetitions: int = Field(default=5, ge=1, le=100)

    #: Percentiles que se reportan, en `(0, 1)`. El encargo pide p50 y p90.
    percentiles: tuple[float, ...] = Field(default=(0.5, 0.9), min_length=1)

    #: Una lectura de cámara que vuelve en menos de esta fracción del intervalo
    #: mediano del bucle encontró el cuadro ya en cola: el bucle lo esperaba a
    #: él y no al revés. Es el respaldo cuando el driver no da marca de tiempo.
    fast_read_fraction: float = Field(default=0.25, gt=0.0, lt=1.0)

    #: Cuánto puede apartarse la mediana de B en dinámicas de su valor esperado
    #: (`motion_confirm_low_ms` más el retraso de la ventana de cierre) antes de
    #: que el reporte lo avise. Dos cuadros a 25 fps.
    dynamic_wait_tolerance_ms: float = Field(default=80.0, gt=0.0, le=5000.0)

    #: Benchmark del DTW (§5 del spec): repeticiones por medida, número de
    #: plantillas que se prueban además de las actuales y de todas, y cuántas
    #: consultas se toman del dataset.
    scaling_repeats: int = Field(default=3, ge=1, le=100)
    scaling_sizes: tuple[int, ...] = Field(default=(1, 10, 25, 50, 100, 200), min_length=1)
    scaling_queries: int = Field(default=20, ge=1, le=1000)

    @model_validator(mode="after")
    def _coherencia(self) -> LatencyConfig:
        if len(set(self.letters)) != len(self.letters):
            msg = f"letters ({self.letters}) tiene repetidas"
            raise ValueError(msg)
        if any(not 0.0 < q < 1.0 for q in self.percentiles):
            msg = f"percentiles ({self.percentiles}) fuera de (0, 1)"
            raise ValueError(msg)
        if any(n < 1 for n in self.scaling_sizes):
            msg = f"scaling_sizes ({self.scaling_sizes}) tiene que ser ≥ 1"
            raise ValueError(msg)
        return self
```

En `class Config(_Section):`, después de `diagnostics: ...`:

```python
    latency: LatencyConfig = Field(default_factory=LatencyConfig)
```

Al final de `config.yaml`:

```yaml

# Desglose de la latencia percibida (`lsm-demo latencia`, ADR 0036).
#
# No cambia nada de la tubería: solo cómo se mide y se reporta la sesión.
latency:
  # Las dinámicas con plantilla (sin LL ni RR) y el mismo número de estáticas.
  letters: [A, B, C, E, I, O, J, K, ENIE, Q, X, Z]
  repetitions: 5
  # El encargo pide p50 y p90.
  percentiles: [0.5, 0.9]
  # Lectura de cámara más corta que esta fracción del intervalo del bucle: el
  # cuadro ya estaba en cola (respaldo si el driver no da marca de tiempo).
  fast_read_fraction: 0.25
  # Desviación tolerada de la mediana de B en dinámicas frente a su valor
  # esperado antes de avisar. Dos cuadros a 25 fps.
  dynamic_wait_tolerance_ms: 80.0
  # Benchmark del escalado del DTW.
  scaling_repeats: 3
  scaling_sizes: [1, 10, 25, 50, 100, 200]
  scaling_queries: 20
```

- [ ] **Step 4: Run test to verify it passes**

Run: `PY -m pytest tests/test_config.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/lsm/config.py config.yaml tests/test_config.py
git commit -m "feat(config): sección latency para el desglose de latencia

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: La `Sonda` en `telemetry.py`

**Files:**
- Modify: `src/lsm/telemetry.py` (imports; clases nuevas al final)
- Test: `tests/test_telemetry.py`

**Interfaces:**
- Produces: `SubStage(StrEnum)` con `PLAUSIBILIDAD, ONE_EURO, RELLENO, FEATURES,
  CLASIFICACION` (valores en minúscula, p. ej. `"one_euro"`); `Sonda(reloj:
  Callable[[], float])` con `medir(etapa) -> ContextManager[None]`,
  `sumar(etapa, segundos: float) -> None`, `cerrar() -> dict[SubStage, float]`
  (segundos acumulados desde el último `cerrar`).

- [ ] **Step 1: Write the failing test** (al final de `tests/test_telemetry.py`; añadir `Sonda, SubStage` al import de `lsm.telemetry`)

```python
def test_la_sonda_acumula_por_subetapa_y_se_vacia_al_cerrar() -> None:
    tiempos = iter([0.0, 0.002, 0.010, 0.013, 0.020, 0.021])
    sonda = Sonda(reloj=lambda: next(tiempos))

    with sonda.medir(SubStage.FEATURES):
        pass
    with sonda.medir(SubStage.ONE_EURO):
        pass
    with sonda.medir(SubStage.FEATURES):
        pass

    assert sonda.cerrar() == pytest.approx(
        {SubStage.FEATURES: 0.003, SubStage.ONE_EURO: 0.003}
    )
    assert sonda.cerrar() == {}


def test_la_sonda_mide_aunque_la_etapa_lance() -> None:
    tiempos = iter([1.0, 1.5])
    sonda = Sonda(reloj=lambda: next(tiempos))

    with pytest.raises(RuntimeError), sonda.medir(SubStage.RELLENO):
        raise RuntimeError("falla dentro")

    assert sonda.cerrar() == pytest.approx({SubStage.RELLENO: 0.5})


def test_la_sonda_rechaza_una_duracion_negativa() -> None:
    sonda = Sonda(reloj=lambda: 0.0)

    with pytest.raises(ValueError, match="negativa"):
        sonda.sumar(SubStage.CLASIFICACION, -0.001)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `PY -m pytest tests/test_telemetry.py -q -k sonda`
Expected: FAIL con `ImportError: cannot import name 'Sonda'`

- [ ] **Step 3: Write minimal implementation**

En los imports de `src/lsm/telemetry.py`: `from collections.abc import Callable,
Iterator, Mapping, Sequence` y `from contextlib import contextmanager`. Al final:

```python
class SubStage(StrEnum):
    """Lo que la sonda reparte **dentro** de la etapa `segmentacion` (ADR 0036).

    No es una `Stage`: no cubre el bucle, sino trozos de una etapa. Lo que la
    segmentación tarda fuera de estas cinco es la máquina de estados, y se
    obtiene por diferencia.
    """

    PLAUSIBILIDAD = "plausibilidad"
    ONE_EURO = "one_euro"
    RELLENO = "relleno"
    FEATURES = "features"
    CLASIFICACION = "clasificacion"


@dataclass
class Sonda:
    """Acumula, cuadro a cuadro, lo que tarda cada `SubStage`.

    El reloj entra **inyectado**, como en `Cronometro`: este módulo no llama a
    `time`, y los tests guionizan el tiempo. Quien la pasa a `run_segmentation`
    llama a `cerrar()` cuando el cuadro termina.
    """

    reloj: Callable[[], float]

    _acumulado: dict[SubStage, float] = field(
        default_factory=dict, init=False, repr=False
    )

    def sumar(self, etapa: SubStage, segundos: float) -> None:
        if segundos < 0.0 or math.isnan(segundos):
            msg = (
                f"la subetapa {etapa.value} midió una duración negativa o no "
                f"numérica ({segundos!r}): el reloj no es monótono"
            )
            raise ValueError(msg)
        self._acumulado[etapa] = self._acumulado.get(etapa, 0.0) + segundos

    @contextmanager
    def medir(self, etapa: SubStage) -> Iterator[None]:
        inicio = self.reloj()
        try:
            yield
        finally:
            self.sumar(etapa, self.reloj() - inicio)

    def cerrar(self) -> dict[SubStage, float]:
        """Lo acumulado desde el último `cerrar`, en segundos; y vuelve a cero."""
        acumulado = self._acumulado
        self._acumulado = {}
        return acumulado
```

- [ ] **Step 4: Run test to verify it passes**

Run: `PY -m pytest tests/test_telemetry.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/lsm/telemetry.py tests/test_telemetry.py
git commit -m "feat(telemetria): sonda de subetapas con reloj inyectado

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: La sonda dentro de `filter_stream` y `run_segmentation` (+ ADR 0036)

**Files:**
- Modify: `src/lsm/plausibility.py:155-180` (`filter_stream`)
- Modify: `src/lsm/segmentation.py` (imports; firma de `run_segmentation`; cuatro puntos de medida; helper `_medir`)
- Create: `docs/adr/0036-sonda-de-latencia.md`
- Test: `tests/test_segmentation.py`, `tests/test_plausibility.py`

**Interfaces:**
- Consumes: `Sonda`, `SubStage` (Task 2).
- Produces: `filter_stream(stream, params, fps, *, sonda: Sonda | None = None)`;
  `run_segmentation(stream, config, classify, *, fps=None, sonda: Sonda | None = None)`.

- [ ] **Step 1: Write the failing tests**

En `tests/test_plausibility.py` (añadir `import itertools`, `from lsm.telemetry import Sonda, SubStage`, y `PlausibilityParams`, `filter_stream` al import de `lsm.plausibility` si no están; `Config`, `canonical_hand`, `to_frame` y `translated` ya se importan):

```python
def test_filter_stream_mide_la_plausibilidad_si_hay_sonda() -> None:
    tic = itertools.count(0.0, 0.001)
    sonda = Sonda(reloj=lambda: next(tic))
    cuadro = to_frame(translated(canonical_hand(), 400.0, 300.0), width=1280, height=720)
    params = PlausibilityParams.from_config(Config())

    sin = list(filter_stream([cuadro] * 3, params, 30.0))
    con = list(filter_stream([cuadro] * 3, params, 30.0, sonda=sonda))

    assert con == sin
    assert set(sonda.cerrar()) == {SubStage.PLAUSIBILIDAD}
```

En `tests/test_segmentation.py` (añadir `import itertools` y `from lsm.telemetry import Sonda, SubStage`), al final del archivo:

```python
# --------------------------------------------------------------------------- #
# La sonda de latencia (ADR 0036): medir no cambia nada
# --------------------------------------------------------------------------- #


def _flujos_de_identidad() -> list[list[FrameSlot]]:
    stroke = trazo((10.0, 0.0, 6), (0.0, 10.0, 6))
    return [
        [*still_frames(10), *moving_frames(8), *still_frames(10)],
        [*stroke, *quieta_tras(stroke, 10)],
        [*_trazo_con_hueco(1), *still_frames(10)],
        [*jittery_frames(12), *still_frames(4)],
    ]


@pytest.mark.parametrize(
    "config",
    [CONFIG, DYNAMIC_CONFIG, Config()],
    ids=["estatica", "dinamica", "fabrica"],
)
def test_la_sonda_no_cambia_ningun_evento(config: Config) -> None:
    for flujo in _flujos_de_identidad():
        sin = list(run_segmentation(iter(flujo), config, PorOrigen(), fps=FPS))
        tic = itertools.count(0.0, 0.001)
        con = list(
            run_segmentation(
                iter(flujo),
                config,
                PorOrigen(),
                fps=FPS,
                sonda=Sonda(reloj=lambda: next(tic)),
            )
        )

        assert con == sin


def _subetapas_vistas(flujo: list[FrameSlot], config: Config) -> set[SubStage]:
    tic = itertools.count(0.0, 0.001)
    sonda = Sonda(reloj=lambda: next(tic))
    vistas: set[SubStage] = set()
    for _ in run_segmentation(iter(flujo), config, PorOrigen(), fps=FPS, sonda=sonda):
        vistas.update(sonda.cerrar())
    vistas.update(sonda.cerrar())
    return vistas


def test_la_sonda_ve_plausibilidad_one_euro_y_features() -> None:
    vistas = _subetapas_vistas(still_frames(12), Config())

    assert {SubStage.PLAUSIBILIDAD, SubStage.ONE_EURO, SubStage.FEATURES} <= vistas


def test_la_sonda_ve_el_relleno_de_un_hueco() -> None:
    vistas = _subetapas_vistas([*_trazo_con_hueco(1), *still_frames(10)], DYNAMIC_CONFIG)

    assert SubStage.RELLENO in vistas
    assert SubStage.FEATURES in vistas
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PY -m pytest tests/test_segmentation.py tests/test_plausibility.py -q -k sonda`
Expected: FAIL con `TypeError: ... got an unexpected keyword argument 'sonda'`

- [ ] **Step 3: Write minimal implementation**

`src/lsm/plausibility.py`: añadir `from lsm.telemetry import Sonda, SubStage` a los imports y sustituir `filter_stream` por:

```python
def filter_stream(
    stream: Iterable[FrameSlot],
    params: PlausibilityParams,
    fps: float,
    *,
    sonda: Sonda | None = None,
) -> Iterator[FrameSlot]:
    """El flujo con los cuadros implausibles convertidos en `InvalidFrame`.

    El tiempo de un cuadro sin marca es `índice · 1000 / fps`
    (`lsm.timing.frame_times_ms`), igual que en el resto de la tubería. El
    cuadro inválido conserva la marca del original, y su `detail` dice qué
    comprobación falló.

    Con `sonda`, cada comprobación se mide como `PLAUSIBILIDAD` (ADR 0036); sin
    ella, el código que corre es el de siempre.
    """
    filtro = PlausibilityFilter(params)
    paso = 1000.0 / fps
    for indice, slot in enumerate(stream):
        if not isinstance(slot, RawFrame):
            yield slot
            continue
        t = slot.timestamp_ms if slot.timestamp_ms is not None else indice * paso
        if sonda is None:
            motivo = filtro.check(slot, t)
        else:
            with sonda.medir(SubStage.PLAUSIBILIDAD):
                motivo = filtro.check(slot, t)
        if motivo is None:
            yield slot
        else:
            yield InvalidFrame(
                reason=InvalidReason.IMPLAUSIBLE,
                detail=motivo.value,
                timestamp_ms=slot.timestamp_ms,
            )
```

`src/lsm/segmentation.py`:

1. Imports: `from contextlib import AbstractContextManager, nullcontext` y
   `from lsm.telemetry import Sonda, SubStage`.
2. Antes de `def run_segmentation(`, el helper:

```python
def _medir(sonda: Sonda | None, etapa: SubStage) -> AbstractContextManager[None]:
    """Un punto de medida de la sonda (ADR 0036); sin sonda, no hace nada."""
    return nullcontext() if sonda is None else sonda.medir(etapa)
```

3. Firma:

```python
def run_segmentation(
    stream: Iterable[FrameSlot],
    config: Config,
    classify: Classify,
    *,
    fps: float | None = None,
    sonda: Sonda | None = None,
) -> Iterator[SegmentationEvent]:
```

   y añadir al final del docstring:

```
    `sonda` (ADR 0036) mide plausibilidad, One Euro, relleno y features para
    el desglose de latencia. No decide nada: con y sin ella los eventos son
    los mismos, cuadro a cuadro, y por eso no cambia
    `SEGMENTATION_SPEC_VERSION`.
```

4. `stream = filter_stream(stream, PlausibilityParams.from_config(config), thresholds.fps)`
   → añadir `sonda=sonda` como último argumento.
5. En `con_huecos_rellenos`, envolver la interpolación:

```python
                    with _medir(sonda, SubStage.RELLENO):
                        rellenos = interpolate_frames(
                            ultimo,
                            usable,
                            len(retenidos),
                            tuple(x.timestamp_ms for _, x in retenidos),
                        )
```

6. One Euro:

```python
        else:
            with _medir(sonda, SubStage.ONE_EURO):
                frame = suavizado.step(
                    frame,
                    frame.timestamp_ms
                    if frame.timestamp_ms is not None
                    else index * paso_ms,
                )
```

7. Las dos extracciones:

```python
        window = Sequence(frames=tuple(buffer))
        with _medir(sonda, SubStage.FEATURES):
            features = extract_sequence_features(window, config)
```

```python
        window = _stable_window(buffer, stable_run, thresholds)
        with _medir(sonda, SubStage.FEATURES):
            window_features = extract_sequence_features(window, config)
```

`docs/adr/0036-sonda-de-latencia.md`:

```markdown
# ADR 0036 — Una sonda de latencia dentro de la segmentación

- **Estado:** aceptada, 2026-09-30.
- **Relacionadas:** ADR 0004 (contrato de segmentación), ADR 0013 (umbrales en
  ms), ADR 0017 (diagnóstico de tracking), spec
  `docs/superpowers/specs/2026-09-30-latencia-desglose-design.md`

## Contexto

Un trabajo de investigación necesita el desglose de la latencia percibida por
etapa. La demo solo ve un bloque, `segmentacion`: lo que `run_segmentation`
tarda en consumir un cuadro. Dentro de ese bloque hay cuatro cosas que pesan
distinto y que no se pueden medir desde fuera del generador —plausibilidad,
One Euro, relleno de huecos y extracción de features— más la clasificación, que
sí llega inyectada.

## Decisión

`run_segmentation` y `plausibility.filter_stream` aceptan un parámetro
**opcional** `sonda: telemetry.Sonda | None = None`. La sonda lleva el reloj
inyectado (el núcleo sigue sin llamar a `time`) y acumula segundos por
`SubStage` en cuatro puntos: `filtro.check`, `suavizado.step`,
`interpolate_frames` y las dos llamadas a `extract_sequence_features`. La
clasificación se mide envolviendo el `classify` inyectado en el CLI. Lo que
queda —la máquina de estados— se obtiene por diferencia.

**No cambia ninguna decisión**: con `None` cada punto es un `nullcontext`, y
un test compara el flujo de eventos con y sin sonda sobre secuencias
sintéticas, con la configuración de fábrica y con las apretadas de los tests.
Por eso `SEGMENTATION_SPEC_VERSION` sigue en 8 y `segmentation.ts` no tiene
nada que reproducir.

## Alternativas descartadas

- **Medir por fuera y reproducir el flujo grabado con funciones envueltas**
  (monkeypatch desde el CLI): no tocaba el núcleo, pero ataba la medida a los
  nombres internos de `segmentation.py` y la rompía en silencio con el primer
  renombre.

## Consecuencias

- Cuesta unas ocho llamadas al reloj por cuadro cuando hay sonda; el reporte
  lo declara.
- Un punto de medida nuevo es una línea `with _medir(sonda, ...)`; quitar la
  sonda entera es revertir este ADR sin tocar ningún umbral.
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `PY -m pytest tests/test_segmentation.py tests/test_plausibility.py tests/test_golden.py -q`
Expected: PASS (golden incluido: nada cambió)

- [ ] **Step 5: Commit**

```bash
git add src/lsm/plausibility.py src/lsm/segmentation.py docs/adr/0036-sonda-de-latencia.md tests/test_segmentation.py tests/test_plausibility.py
git commit -m "feat(segmentacion): sonda opcional de latencia, sin cambiar eventos (ADR 0036)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: Marca del driver, búfer reportado y árbol sucio

**Files:**
- Modify: `src/lsm/io/camera.py` (`CameraFrame`, `Camera.read`, método nuevo)
- Modify: `src/lsm/io/corpus.py` (función nueva tras `git_commit`)
- Test: `tests/test_camera_duplicates.py`, `tests/test_io_corpus_git.py` (nuevo)

**Interfaces:**
- Produces: `CameraFrame.driver_timestamp_ms: float | None = None`;
  `Camera.reported_buffer_size() -> float | None`; `git_dirty(repo: Path) -> bool | None`.

- [ ] **Step 1: Write the failing tests**

En `tests/test_camera_duplicates.py`, sustituir `_CapturaFalsa` por una que
también responda a `get` (los tests existentes la usan; sin `get` romperían):

```python
class _CapturaFalsa:
    """Devuelve una lista de imágenes en orden, como `cv2.VideoCapture.read`.

    `get(CAP_PROP_POS_MSEC)` da la marca del driver del último cuadro leído:
    `paso_ms` por lectura, o 0 si `paso_ms` es 0 (driver sin marca).
    """

    def __init__(
        self, imagenes: list[Any], paso_ms: float = 0.0, bufer: float = 0.0
    ) -> None:
        self.imagenes = imagenes
        self.paso_ms = paso_ms
        self.bufer = bufer
        self.marca = 0.0

    def read(self) -> tuple[bool, Any]:
        self.marca += self.paso_ms
        return (True, self.imagenes.pop(0)) if self.imagenes else (False, None)

    def get(self, prop: int) -> float:
        import cv2

        if prop == cv2.CAP_PROP_POS_MSEC:
            return self.marca
        if prop == cv2.CAP_PROP_BUFFERSIZE:
            return self.bufer
        return 0.0
```

y `_camara` acepta las opciones de la captura:

```python
def _camara(
    imagenes: list[Any], *, paso_ms: float = 0.0, bufer: float = 0.0, **opciones: Any
) -> Any:
    from lsm.io.camera import Camera

    base: dict[str, Any] = {"thumbnail_px": 8, "drop_duplicates": True}
    base.update(opciones)
    camara = Camera(index=0, width=64, height=48, fps=30, **base)
    camara._capture = _CapturaFalsa(imagenes, paso_ms=paso_ms, bufer=bufer)
    return camara
```

Tests nuevos al final:

```python
def test_cada_cuadro_lleva_la_marca_del_driver() -> None:
    pytest.importorskip("cv2")
    camara = _camara([_imagen(10), _imagen(200)], paso_ms=33.0)

    assert camara.read().driver_timestamp_ms == 33.0
    assert camara.read().driver_timestamp_ms == 66.0


def test_un_driver_sin_marca_no_inventa_una() -> None:
    pytest.importorskip("cv2")
    camara = _camara([_imagen(10)], paso_ms=0.0)

    assert camara.read().driver_timestamp_ms is None


def test_la_marca_es_la_del_cuadro_entregado_y_no_la_del_repetido() -> None:
    pytest.importorskip("cv2")
    a, b = _imagen(10), _imagen(200)
    camara = _camara([a, a.copy(), a.copy(), b], paso_ms=10.0)

    camara.read()
    assert camara.read().driver_timestamp_ms == 40.0


def test_el_bufer_reportado_es_none_si_el_driver_no_lo_dice() -> None:
    pytest.importorskip("cv2")

    assert _camara([], bufer=0.0).reported_buffer_size() is None
    assert _camara([], bufer=4.0).reported_buffer_size() == 4.0
```

`tests/test_io_corpus_git.py`:

```python
"""`git_dirty`: el reporte de latencia dice si el árbol tenía cambios."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from lsm.io.corpus import git_dirty


def test_fuera_de_un_repositorio_no_se_sabe(tmp_path: Path) -> None:
    assert git_dirty(tmp_path) is None


def test_distingue_un_arbol_limpio_de_uno_con_cambios(tmp_path: Path) -> None:
    if shutil.which("git") is None:
        pytest.skip("sin git")

    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "prueba@example.com")
    git("config", "user.name", "prueba")
    (tmp_path / "a.txt").write_text("uno", encoding="utf-8")
    git("add", "a.txt")
    git("commit", "-q", "-m", "uno")

    assert git_dirty(tmp_path) is False
    (tmp_path / "a.txt").write_text("dos", encoding="utf-8")
    assert git_dirty(tmp_path) is True
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PY -m pytest tests/test_camera_duplicates.py tests/test_io_corpus_git.py -q`
Expected: FAIL (`driver_timestamp_ms` no existe; `git_dirty` no existe). Los
tests de cámara se saltan si el `.venv` no tiene OpenCV: en ese caso el fallo
visible es solo el de `git_dirty`, y los de cámara se verifican en el paso 4
desde Windows (`& $HOME\lsm-win\Scripts\python.exe -m pytest tests/test_camera_duplicates.py -q`).

- [ ] **Step 3: Write minimal implementation**

`src/lsm/io/camera.py`: `import math` arriba. En `CameraFrame`, tras
`skipped_duplicates`:

```python
    #: Marca de tiempo del driver (`CAP_PROP_POS_MSEC`) del cuadro entregado, en
    #: ms de su propio reloj, o `None` si el driver no la da (0, negativa o no
    #: numérica). Con ella se mide la edad del cuadro (ADR 0036); su origen no
    #: es el de `perf_counter`, así que solo valen las diferencias.
    driver_timestamp_ms: float | None = None
```

En `Camera.read`, justo después del `while True: ... break`:

```python
        marca = float(self._capture.get(cv2.CAP_PROP_POS_MSEC))
```

y en el `return CameraFrame(...)` añadir:

```python
            driver_timestamp_ms=marca if math.isfinite(marca) and marca > 0.0 else None,
```

Método nuevo tras `negotiated`:

```python
    def reported_buffer_size(self) -> float | None:
        """`CAP_PROP_BUFFERSIZE` leído de vuelta, o `None` si el driver no lo dice.

        MSMF suele no informarlo. Se anota en el reporte de latencia tal cual:
        el búfer efectivo se mide aparte, con la edad de los cuadros.
        """
        if self._capture is None:
            raise CameraError("la cámara no está abierta: llama a open() primero")
        import cv2

        valor = float(self._capture.get(cv2.CAP_PROP_BUFFERSIZE))
        return valor if math.isfinite(valor) and valor > 0.0 else None
```

`src/lsm/io/corpus.py`, tras `git_commit`:

```python
def git_dirty(repo: Path) -> bool | None:
    """Si el árbol tiene cambios sin confirmar en archivos versionados.

    `None` si no hay repositorio ni `git`. Un reporte medido con cambios sin
    confirmar no se reproduce desde su commit, y tiene que decirlo.
    """
    try:
        salida = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if salida.returncode != 0:
        return None
    return bool(salida.stdout.strip())
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `PY -m pytest tests/test_camera_duplicates.py tests/test_io_corpus_git.py tests/test_tracking_diagnostics.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/lsm/io/camera.py src/lsm/io/corpus.py tests/test_camera_duplicates.py tests/test_io_corpus_git.py
git commit -m "feat(camara): marca del driver por cuadro y búfer reportado

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: `latency.py` — modelo de datos y edad del cuadro

**Files:**
- Create: `src/lsm/latency.py`
- Modify: `CLAUDE.md` (lista de código puro, regla 2)
- Test: `tests/test_latency.py` (nuevo)

**Interfaces:**
- Consumes: eventos de `lsm.segmentation`; `telemetry.percentil`.
- Produces:
  - `CuadroMedido` (frozen): `indice: int, inicio_ms, recibido_ms, deteccion_fin_ms,
    registro_fin_ms, dibujo_fin_ms, presentacion_fin_ms: float,
    segmentacion_fin_ms: float | None, driver_ms: float | None = None,
    sub_ms: Mapping[str, float] = {}, velocidad_ventana: float | None = None,
    prompt: str | None = None, repeticion: int | None = None`; métodos
    `etapas() -> dict[str, float]`, `lectura_ms` (property).
  - `ETAPAS_DEL_BUCLE: tuple[str, ...] = ("camara", "deteccion", "registro", "dibujo", "presentacion", "segmentacion")`
  - `SUBETAPAS: tuple[str, ...]` = valores de `SubStage` + `"maquina"`.
  - `TipoEvento(StrEnum)`; `EventoMedido` (frozen): `tipo: TipoEvento, cuadro: int,
    visto_en: int, etiqueta: str | None = None, origen: str | None = None,
    largo_ventana: int = 0, inicio_ventana: int = 0, motivo: str | None = None,
    anterior: str | None = None, actual: str | None = None`.
  - `evento_medido(evento: SegmentationEvent, visto_en: int) -> EventoMedido | None`
  - `LlamadaClasificacion` (frozen): `visto_en: int, origen: str, ms: float, plantillas: int`.
  - `EdadCuadros` (frozen): `edades_ms: tuple[float, ...], bufer: tuple[int, ...],
    intervalo_driver_ms: float | None, lecturas_en_cola: float | None,
    medible: bool, por_cuadro: Mapping[int, float]`.
  - `intervalo_del_bucle(cuadros) -> float | None`;
    `medir_edad(cuadros, fast_read_fraction: float) -> EdadCuadros`.

- [ ] **Step 1: Write the failing test** (`tests/test_latency.py`)

```python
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
from lsm.segmentation import LetterEmitted, StateChanged, State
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

    bucle = sum(etapas[e] for e in ("camara", "deteccion", "registro", "dibujo", "presentacion", "segmentacion"))
    assert bucle == pytest.approx(PASO)
    assert etapas["maquina"] == pytest.approx(etapas["segmentacion"] - 3.5)
    assert etapas["features"] == 2.0


def test_el_ultimo_cuadro_no_tiene_segmentacion() -> None:
    c = CuadroMedido(
        indice=0, inicio_ms=0.0, recibido_ms=1.0, deteccion_fin_ms=2.0,
        registro_fin_ms=3.0, dibujo_fin_ms=4.0, presentacion_fin_ms=5.0,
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
    cambio = evento_medido(StateChanged(frame_index=7, previous=State.STABLE, current=State.TRACKING), visto_en=7)

    assert medido == EventoMedido(
        tipo=TipoEvento.LETTER_EMITTED, cuadro=7, visto_en=9, etiqueta="J",
        origen="DYNAMIC", largo_ventana=3,
    )
    assert cambio is not None and (cambio.anterior, cambio.actual) == ("STABLE", "TRACKING")


def test_la_edad_es_el_exceso_sobre_el_cuadro_mas_fresco() -> None:
    # El driver entrega cada 40 ms; el bucle recibe los cuadros 0-2 al instante
    # y los 3-5 con 80 ms de retraso (dos cuadros en cola).
    cuadros = [
        cuadro(i, paso=40.0, driver=1000.0 + 40.0 * i)
        for i in range(3)
    ] + [
        CuadroMedido(
            indice=i, inicio_ms=40.0 * i + 80.0, recibido_ms=40.0 * i + 81.0,
            deteccion_fin_ms=40.0 * i + 82.0, registro_fin_ms=40.0 * i + 83.0,
            dibujo_fin_ms=40.0 * i + 84.0, presentacion_fin_ms=40.0 * i + 85.0,
            segmentacion_fin_ms=40.0 * (i + 1) + 80.0, driver_ms=1000.0 + 40.0 * i,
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `PY -m pytest tests/test_latency.py -q`
Expected: FAIL con `ModuleNotFoundError: No module named 'lsm.latency'`

- [ ] **Step 3: Write minimal implementation** (`src/lsm/latency.py`)

```python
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
```

En `CLAUDE.md`, regla 2: en la lista de módulos puros, cambiar
`` `plausibility.py`, `preprocessing.py`, `one_euro.py` y `` por
`` `plausibility.py`, `preprocessing.py`, `one_euro.py`, `latency.py` y ``.

- [ ] **Step 4: Run test to verify it passes**

Run: `PY -m pytest tests/test_latency.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/lsm/latency.py tests/test_latency.py CLAUDE.md
git commit -m "feat(latencia): cuadros medidos, eventos reducidos y edad del cuadro

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: Fin de seña y reparto A/B/C/D

**Files:**
- Modify: `src/lsm/tracking_diagnostics.py:872-894` (`_stroke_latencies` usa el helper nuevo)
- Modify: `src/lsm/latency.py` (append)
- Test: `tests/test_latency.py`, `tests/test_tracking_diagnostics.py`

**Interfaces:**
- Consumes: Task 5; `segmentation.FrameThresholds`, `frames_from_ms`, `RejectionReason`.
- Produces:
  - `tracking_diagnostics.last_moving_frame(velocities: Sequence[float | None], before: int, start: int, threshold: float) -> int | None`
  - `Causa(StrEnum)`: `ESTABILIDAD, ACUMULACION, COOLDOWN_RECHAZO, CERROJO, REPOSO_DE_CIERRE, HUECO_SOSTENIDO, OTRA`
  - `Repeticion(prompt, repeticion, inicio, fin)`; `repeticiones(cuadros) -> tuple[Repeticion, ...]`
  - `Muestra` (ver código) con `total_ms` (property)
  - `Desglose(muestras, sin_letra, erroneas, sin_fin)`
  - `espera_dinamica_esperada_ms(config: Config, fps: float) -> float`
  - `desglosar(cuadros, eventos, llamadas, edad, config, fps) -> Desglose`

- [ ] **Step 1: Write the failing tests**

En `tests/test_tracking_diagnostics.py` (importar `last_moving_frame`):

```python
def test_el_ultimo_cuadro_en_movimiento_se_busca_hacia_atras() -> None:
    velocidades = [None, 0.9, 0.9, 0.3, None, 0.1]

    assert last_moving_frame(velocidades, before=6, start=0, threshold=0.6) == 2
    assert last_moving_frame(velocidades, before=6, start=3, threshold=0.6) is None
```

En `tests/test_latency.py`, imports adicionales:

```python
from lsm.config import Config
from lsm.latency import (
    Causa,
    EdadCuadros,
    LlamadaClasificacion,
    desglosar,
    espera_dinamica_esperada_ms,
    repeticiones,
)
from lsm.segmentation import RejectionReason, frames_from_ms, run_segmentation
from lsm.tracking_diagnostics import velocity_between
from lsm.types import RawFrame
```

y los tests:

```python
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
EDAD_CERO = EdadCuadros((), (), None, None, True, {})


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


def _dinamica_guionizada(config: Config, paso_px: float) -> tuple[list[CuadroMedido], list[EventoMedido]]:
    """Un trazo de 8 cuadros que para en seco, y la mano quieta 14 más."""
    trazo = [_mano(400.0 + paso_px * k) for k in range(9)]
    flujo = [*trazo, *([trazo[-1]] * 14)]
    velocidades = _velocidades(flujo, config)
    cuadros = [
        cuadro(i, velocidad=velocidades[i], prompt="J") for i in range(len(flujo))
    ]

    def clasifica(_s: Sequence, origen: WindowOrigin) -> Prediction:
        return Prediction(label="J" if origen is WindowOrigin.DYNAMIC else "I", confidence=0.95)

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
    assert muestra.b_por_causa == pytest.approx({Causa.REPOSO_DE_CIERRE.value: esperado})


def test_la_espera_esperada_con_la_configuracion_de_produccion() -> None:
    config = Config.model_validate(
        {"segmentation": {"motion_confirm_low_ms": 667.0, "closing_window_ms": 150.0, "velocity_window_ms": 100.0}}
    )

    # A 25 fps: 17 + 4 - 3 = 18 cuadros de 40 ms.
    assert espera_dinamica_esperada_ms(config, 25.0) == pytest.approx(720.0)


def test_b_de_una_estatica_se_reparte_entre_estabilidad_acumulacion_y_cooldown() -> None:
    config = _config()
    cuadros = [cuadro(i, paso=40.0) for i in range(20)]
    eventos = [
        EventoMedido(TipoEvento.WINDOW_STABLE, cuadro=10, visto_en=10, largo_ventana=3),
        EventoMedido(TipoEvento.EVIDENCE_ACCUMULATED, cuadro=11, visto_en=11, etiqueta="A", largo_ventana=4),
        EventoMedido(TipoEvento.EVIDENCE_ACCUMULATED, cuadro=12, visto_en=12, etiqueta="A", largo_ventana=5),
        EventoMedido(TipoEvento.WINDOW_REJECTED, cuadro=13, visto_en=13, motivo=RejectionReason.LOW_CONFIDENCE.value),
        # Recortada en T_max: su largo NO dice dónde llegó la mano.
        EventoMedido(TipoEvento.LETTER_EMITTED, cuadro=16, visto_en=16, etiqueta="A", origen="STABLE", largo_ventana=5),
    ]

    (muestra,) = desglosar(cuadros, eventos, [], SIN_EDAD, config, FPS).muestras

    assert muestra.fin == 8  # WindowStable 10, ventana de 3: llegó en el 8
    assert not muestra.dinamica
    assert muestra.b_ms == pytest.approx(8 * 40.0)
    assert muestra.b_por_causa == pytest.approx(
        {
            Causa.ESTABILIDAD.value: 80.0,  # cuadros 9 y 10
            Causa.ACUMULACION.value: 80.0,  # 11 y 12
            Causa.COOLDOWN_RECHAZO.value: 160.0,  # 13, 14, 15 y el 16 que lo sigue
        }
    )
    assert muestra.b_cuadros_por_causa[Causa.COOLDOWN_RECHAZO.value] == 4


def test_un_hueco_sostenido_alarga_b_hasta_el_cuadro_en_que_se_vio() -> None:
    config = _config()
    cuadros = [cuadro(i, paso=40.0) for i in range(20)]
    eventos = [
        EventoMedido(TipoEvento.WINDOW_STABLE, cuadro=10, visto_en=10, largo_ventana=2),
        EventoMedido(TipoEvento.LETTER_EMITTED, cuadro=10, visto_en=12, etiqueta="A", origen="STABLE", largo_ventana=2),
    ]

    (muestra,) = desglosar(cuadros, eventos, [], SIN_EDAD, config, FPS).muestras

    assert muestra.visto_en == 12
    assert muestra.b_por_causa[Causa.HUECO_SOSTENIDO.value] == pytest.approx(80.0)
    assert muestra.b_ms == pytest.approx((12 - 9) * 40.0)


def test_a_mas_b_mas_c_mas_d_es_el_total_exacto() -> None:
    config = _config()
    cuadros = [cuadro(i, paso=40.0) for i in range(20)]
    edad = EdadCuadros((5.0,), (0,), 40.0, None, True, {9: 5.0})
    eventos = [
        EventoMedido(TipoEvento.WINDOW_STABLE, cuadro=10, visto_en=10, largo_ventana=2),
        EventoMedido(TipoEvento.LETTER_EMITTED, cuadro=10, visto_en=10, etiqueta="A", origen="STABLE", largo_ventana=2),
    ]
    llamadas = [LlamadaClasificacion(visto_en=10, origen="STABLE", ms=0.4, plantillas=0)]

    (m,) = desglosar(cuadros, eventos, llamadas, edad, config, FPS).muestras

    assert m.a_ms == 5.0 and m.a_medida
    assert m.total_ms == pytest.approx(cuadros[11].presentacion_fin_ms - cuadros[9].recibido_ms + 5.0)
    assert m.c_ms == pytest.approx(cuadros[10].segmentacion_fin_ms - cuadros[10].recibido_ms)  # type: ignore[operator]
    assert m.d_ms == pytest.approx(cuadros[11].presentacion_fin_ms - cuadros[11].inicio_ms)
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
        EventoMedido(TipoEvento.LETTER_EMITTED, cuadro=8, visto_en=8, etiqueta="S", origen="STABLE", largo_ventana=2),
        EventoMedido(TipoEvento.WINDOW_STABLE, cuadro=15, visto_en=15, largo_ventana=2),
        # Emitida en el último cuadro: no hay `e + 1` que la muestre.
        EventoMedido(TipoEvento.LETTER_EMITTED, cuadro=15, visto_en=15, etiqueta="A", origen="STABLE", largo_ventana=2),
    ]

    desglose = desglosar(cuadros, eventos, [], SIN_EDAD, config, FPS)

    assert desglose.muestras == ()
    assert desglose.sin_letra == (("A", 1), ("A", 2))
    assert desglose.erroneas == (("A", 2, "S"),)
    assert desglose.sin_fin == (("A", 3),)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PY -m pytest tests/test_latency.py tests/test_tracking_diagnostics.py -q`
Expected: FAIL con `ImportError` (`last_moving_frame`, `desglosar`, ...)

- [ ] **Step 3: Write minimal implementation**

`src/lsm/tracking_diagnostics.py`: añadir antes de `_stroke_latencies` y
reescribir esta para usarla (misma salida):

```python
def last_moving_frame(
    velocities: Sequence[float | None], before: int, start: int, threshold: float
) -> int | None:
    """El último cuadro de `[start, before)` con velocidad ≥ `threshold`.

    Es la definición de «fin del trazo» de la latencia de la §5.1, y la que usa
    el desglose de latencia (`lsm.latency`): los dos tienen que medir lo mismo.
    """
    return next(
        (
            i
            for i in range(before - 1, start - 1, -1)
            if (v := velocities[i]) is not None and v >= threshold
        ),
        None,
    )


def _stroke_latencies(
    records: Sequence[FrameRecord],
    events: Sequence[SessionEvent],
    start: int,
    motion_threshold_per_s: float,
) -> tuple[float, ...]:
    """Fin del trazo → entrega, en ms, por cada `WindowDynamic`."""
    velocidades = [r.velocity_window for r in records]
    latencias: list[float] = []
    for e in events:
        if e.kind != "WindowDynamic" or e.frame_index >= len(records):
            continue
        fin = last_moving_frame(
            velocidades, e.frame_index, start, motion_threshold_per_s
        )
        if fin is not None:
            latencias.append(records[e.frame_index].wall_ms - records[fin].wall_ms)
    return tuple(latencias)
```

`src/lsm/latency.py`: imports adicionales

```python
from lsm.config import Config
from lsm.segmentation import FrameThresholds, RejectionReason, frames_from_ms
from lsm.tracking_diagnostics import last_moving_frame
from lsm.types import WindowOrigin
```

y al final del módulo:

```python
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
            if e.tipo is TipoEvento.LETTER_EMITTED and rep.inicio <= e.visto_en < rep.fin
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
            _muestra(rep, emision, fin, dinamica, causas, cuadros, llamadas, edad, rapida)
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
    assert fin_seg is not None  # lo comprobó `desglosar`
    etapas_c = actual.etapas()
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
        c_por_etapa={k: v for k, v in etapas_c.items() if k != "camara"},
        d_ms=siguiente.presentacion_fin_ms - siguiente.inicio_ms,
        d_por_etapa={k: etapas_d[k] for k in ETAPAS_DEL_BUCLE[:5]},
        llamadas_knn=sum(
            1
            for ll in llamadas
            if ll.origen == WindowOrigin.STABLE.value and rep.inicio <= ll.visto_en <= j
        ),
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `PY -m pytest tests/test_latency.py tests/test_tracking_diagnostics.py -q`
Expected: PASS. Si `test_b_de_una_dinamica...` falla por un cuadro, **no**
ajustes el test: imprime `muestra.fin`, el `cuadro` del `WindowDynamic` y las
velocidades, y revisa la aritmética de `espera_dinamica_esperada_ms` contra
`run_segmentation` (el cierre usa `closing_window_frames` y el umbral es
`motion_threshold`).

- [ ] **Step 5: Commit**

```bash
git add src/lsm/latency.py src/lsm/tracking_diagnostics.py tests/test_latency.py tests/test_tracking_diagnostics.py
git commit -m "feat(latencia): fin de seña y reparto A/B/C/D por letra

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7: Resumen y reporte Markdown

**Files:**
- Modify: `src/lsm/latency.py` (append)
- Test: `tests/test_latency.py`

**Interfaces:**
- Consumes: Tasks 5-6; `vocabulary.DYNAMIC_LABELS`.
- Produces:
  - `Cuantiles(n: int, valores: tuple[float, ...])`; `cuantiles(valores, qs) -> Cuantiles`
  - `avisos(desglose, edad, config, fps) -> list[str]`
  - `render_reporte(metadata: Mapping[str, object], desglose: Desglose, cuadros, llamadas, edad, escalado: Escalado | str | None, config, fps) -> str`
    (`Escalado` llega en Task 8; aquí se acepta `object | str | None` y se
    tipa como `Escalado | str | None` en Task 8 — ver Step 3).

- [ ] **Step 1: Write the failing tests**

```python
from lsm.latency import avisos, cuantiles, render_reporte


def test_cuantiles_de_una_serie_vacia_dicen_n_cero() -> None:
    assert cuantiles([], (0.5, 0.9)).n == 0
    assert cuantiles([1.0, 3.0], (0.5,)).valores == (2.0,)


def _sesion_estatica() -> tuple[Config, list[CuadroMedido], list[EventoMedido]]:
    config = _config()
    cuadros = [cuadro(i, paso=40.0, sub={"features": 0.5}) for i in range(20)]
    eventos = [
        EventoMedido(TipoEvento.WINDOW_STABLE, cuadro=10, visto_en=10, largo_ventana=2),
        EventoMedido(TipoEvento.LETTER_EMITTED, cuadro=10, visto_en=10, etiqueta="A", origen="STABLE", largo_ventana=2),
    ]
    return config, cuadros, eventos


def test_el_reporte_trae_todas_las_secciones_y_n_cero_sin_dividir() -> None:
    config, cuadros, eventos = _sesion_estatica()
    desglose = desglosar(cuadros, eventos, [], SIN_EDAD, config, FPS)

    texto = render_reporte(
        {"commit": "abc123", "fecha": "2026-09-30"},
        desglose, cuadros, [], SIN_EDAD, "omitido: --sin-escalado", config, FPS,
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
    assert "| dinámicas | 0 |" in texto
    assert "omitido: --sin-escalado" in texto
    assert "no medible" in texto


def test_avisa_si_b_de_dinamicas_se_aparta_del_valor_esperado() -> None:
    config = _config(ventana=1, cierre=3)
    cuadros, eventos = _dinamica_guionizada(config, 10.0)
    desglose = desglosar(cuadros, eventos, [], SIN_EDAD, config, FPS)

    assert not [a for a in avisos(desglose, SIN_EDAD, config, FPS) if "B de dinámicas" in a]

    lejos = Config.model_validate(
        {**config.model_dump(mode="json"), "latency": {"dynamic_wait_tolerance_ms": 1.0}}
    )
    # Otra configuración para el esperado: el cierre de 5 cuadros espera 2 más.
    otra = Config.model_validate(
        {
            **lejos.model_dump(mode="json"),
            "segmentation": {**lejos.segmentation.model_dump(mode="json"), "closing_window_ms": _ms(5)},
        }
    )
    assert [a for a in avisos(desglose, SIN_EDAD, otra, FPS) if "B de dinámicas" in a]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PY -m pytest tests/test_latency.py -q -k "reporte or avisa or cuantiles"`
Expected: FAIL con `ImportError`

- [ ] **Step 3: Write minimal implementation** (append a `src/lsm/latency.py`; añadir `import math` y `from lsm.vocabulary import DYNAMIC_LABELS`)

```python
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

    # 1. Total
    filas_total: list[list[str]] = []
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
        filas_total.append(fila)
    lineas += [
        "## 1. Total: fin de seña → letra en pantalla (ms)",
        "",
        "A = edad del cuadro de fin; B = espera por diseño; C = cómputo del cuadro "
        "que emite (incluye su preview, que se dibuja antes de segmentar); D = el "
        "cuadro siguiente hasta `imshow`. A + B + C + D = total.",
        "",
        _tabla(
            ["clase", "n", *[f"total {c}" for c in cab_q], *[f"{p} {c}" for p in "ABCD" for c in cab_q]],
            filas_total,
        ),
        "",
        f"Sin letra: {len(desglose.sin_letra)} · letra equivocada: "
        f"{len(desglose.erroneas)} · sin fin ubicable o sesión cortada: "
        f"{len(desglose.sin_fin)}.",
        "",
    ]

    # 2. Espera por diseño
    nominal = _nominales(config, fps)
    filas_b: list[list[str]] = []
    for nombre, din in _CLASES:
        ms = [m for m in desglose.muestras if m.dinamica == din]
        for causa in Causa:
            valores = [m.b_por_causa.get(causa.value, 0.0) for m in ms if causa.value in m.b_por_causa]
            cuadros_c = [float(m.b_cuadros_por_causa[causa.value]) for m in ms if causa.value in m.b_cuadros_por_causa]
            if not valores:
                continue
            filas_b.append(
                [nombre, causa.value, str(len(valores)), *_q(cuantiles(valores, qs)),
                 *_q(cuantiles(cuadros_c, qs), 0), nominal.get(causa, "—")]
            )
        limitados = sum(m.b_limitados_por_computo for m in ms)
        total_b = sum(m.b_cuadros for m in ms)
        filas_b.append(
            [nombre, "limitados por cómputo", str(total_b), f"{100 * limitados / total_b:.0f} %" if total_b else "—"]
            + [""] * (2 * len(qs) - 1)
            + ["lectura < fast_read_fraction × intervalo"]
        )
    lineas += [
        "## 2. Espera por diseño (B), por causa",
        "",
        f"Valor esperado de B en dinámicas: {espera_dinamica_esperada_ms(config, fps):.0f} ms "
        "(`motion_confirm_low_ms` + retraso de la ventana de cierre, a la tasa medida).",
        "",
        _tabla(
            ["clase", "causa", "n", *[f"ms {c}" for c in cab_q], *[f"cuadros {c}" for c in cab_q], "nominal"],
            filas_b,
        ),
        "",
    ]

    # 3. Cómputo por etapa y por cuadro
    por_clase = _etapas_por_clase(cuadros)
    lineas += [
        "## 3. Cómputo por etapa, por cuadro (ms)",
        "",
        "Las subetapas (sangradas) están dentro de `segmentacion`; `maquina` es el "
        "residuo e incluye el consumo de eventos de la demo.",
        "",
        _tabla(
            ["etapa", *[f"{n} {c}" for n, _ in _CLASES for c in cab_q]],
            [
                [
                    ("  " if etapa in SUBETAPAS else "") + etapa,
                    *[x for n, _ in _CLASES for x in _q(cuantiles(por_clase[n].get(etapa, []), qs), 2)],
                ]
                for etapa in (*ETAPAS_DEL_BUCLE, *SUBETAPAS)
            ],
        ),
        "",
    ]

    # 4. Clasificación
    knn = [ll.ms for ll in llamadas if ll.origen == WindowOrigin.STABLE.value]
    dtw = [ll for ll in llamadas if ll.origen == WindowOrigin.DYNAMIC.value]
    por_letra = [float(m.llamadas_knn) for m in desglose.muestras if not m.dinamica]
    lineas += [
        "## 4. Clasificación",
        "",
        _tabla(
            ["medida", "n", *cab_q],
            [
                ["kNN: ms por llamada", str(len(knn)), *_q(cuantiles(knn, qs), 2)],
                ["kNN: llamadas por letra", str(len(por_letra)), *_q(cuantiles(por_letra, qs), 0)],
                ["DTW: ms por trazo", str(len(dtw)), *_q(cuantiles([ll.ms for ll in dtw], qs), 2)],
                ["DTW: plantillas comparadas", str(len(dtw)), *_q(cuantiles([float(ll.plantillas) for ll in dtw], qs), 0)],
            ],
        ),
        "",
    ]

    # 5. Edad del cuadro
    lineas += ["## 5. Edad del cuadro y búfer", ""]
    if edad.medible:
        bufer = [float(b) for b in edad.bufer]
        lineas += [
            _tabla(
                ["medida", "n", *cab_q, "máx"],
                [
                    ["edad (exceso sobre el más fresco, ms)", str(len(edad.edades_ms)), *_q(cuantiles(edad.edades_ms, qs)), f"{max(edad.edades_ms):.1f}"],
                    ["búfer efectivo (cuadros)", str(len(bufer)), *_q(cuantiles(bufer, qs), 0), str(max(edad.bufer))],
                ],
            ),
            "",
            f"Intervalo del driver: {edad.intervalo_driver_ms:.1f} ms.",
        ]
    else:
        lineas.append("Edad: no medible (el driver no dio marcas de tiempo que avancen).")
    if edad.lecturas_en_cola is not None:
        lineas.append(
            f"Lecturas que encontraron el cuadro ya en cola: {100 * edad.lecturas_en_cola:.0f} %."
        )
    lineas.append("")

    # 6. Escalado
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


def _tabla(cabeceras: AbcSequence[str], filas: AbcSequence[AbcSequence[str]]) -> str:
    lineas = ["| " + " | ".join(cabeceras) + " |", "|" + "---|" * len(cabeceras)]
    lineas += ["| " + " | ".join(fila) + " |" for fila in filas]
    return "\n".join(lineas)


def _nominales(config: Config, fps: float) -> dict[Causa, str]:
    s = config.segmentation
    u = FrameThresholds.from_config(config, fps)
    return {
        Causa.ESTABILIDAD: f"{s.stable_ms:.0f} ms ({u.stable_frames} c)",
        Causa.COOLDOWN_RECHAZO: f"{s.reject_cooldown_ms:.0f} ms ({u.reject_cooldown_frames} c)",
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
```

`Escalado` y `render_escalado` llegan en Task 8. Para que este task compile solo,
añade ahora al final del módulo los stubs mínimos que Task 8 sustituye:

```python
@dataclass(frozen=True, slots=True)
class Escalado:
    """Resultado del benchmark del DTW (Task 8 lo completa)."""


def render_escalado(escalado: Escalado, cab_q: AbcSequence[str]) -> list[str]:
    del escalado, cab_q
    return []
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `PY -m pytest tests/test_latency.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/lsm/latency.py tests/test_latency.py
git commit -m "feat(latencia): percentiles por etapa y reporte Markdown

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 8: Benchmark del escalado del DTW

**Files:**
- Modify: `src/lsm/latency.py` (sustituir los stubs de `Escalado` y `render_escalado`)
- Test: `tests/test_latency.py`

**Interfaces:**
- Consumes: `classifiers.dynamic_dtw` (`DynamicDtwClassifier`, `Template`,
  `dtw_distance`, `dynamic_rows`, `label_distances`); `types.Sample`.
- Produces:
  - `ajuste_lineal(xs, ys) -> tuple[float, float, float | None]` (a, b, R²)
  - `PuntoEscalado(plantillas: int, ms: Cuantiles)`
  - `Escalado(extraccion_ms, comparacion_ms: Cuantiles, puntos: tuple[PuntoEscalado, ...], a_ms, b_ms: float, r2: float | None, actuales: int, todas: int, consultas: int)`
  - `medir_escalado(muestras: Sequence[Sample], config: Config, reloj: Callable[[], float]) -> Escalado | None`
  - `render_escalado(escalado, cab_q) -> list[str]`

- [ ] **Step 1: Write the failing tests**

```python
import itertools

from lsm.latency import ajuste_lineal, medir_escalado
from lsm.synthetic import synthetic_dynamic_samples


def test_el_ajuste_lineal_recupera_la_recta_exacta() -> None:
    a, b, r2 = ajuste_lineal([1.0, 2.0, 4.0], [3.0, 5.0, 9.0])

    assert (a, b) == pytest.approx((1.0, 2.0))
    assert r2 == pytest.approx(1.0)


def test_el_ajuste_de_una_sola_x_no_tiene_pendiente() -> None:
    a, b, r2 = ajuste_lineal([3.0, 3.0], [1.0, 2.0])

    assert b == 0.0 and r2 is None


def test_el_escalado_compara_contra_otras_personas_y_cubre_todos_los_tamanos() -> None:
    muestras = synthetic_dynamic_samples(("J", "K", "Q"), signers=3, repetitions=3)
    config = Config.model_validate(
        {
            "dtw": {"templates_per_signer": 1},
            "latency": {"scaling_sizes": [1, 4], "scaling_queries": 3, "scaling_repeats": 1},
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


def test_sin_muestras_no_hay_escalado() -> None:
    assert medir_escalado((), Config(), reloj=lambda: 0.0) is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PY -m pytest tests/test_latency.py -q -k "ajuste or escalado"`
Expected: FAIL con `ImportError`

- [ ] **Step 3: Write minimal implementation**

Imports adicionales en `src/lsm/latency.py`:

```python
from collections.abc import Callable

from lsm.classifiers.dynamic_dtw import (
    DynamicDtwClassifier,
    Rows,
    Template,
    dtw_distance,
    dynamic_rows,
    label_distances,
)
from lsm.types import Sample
```

Sustituir los stubs de Task 7 por:

```python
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
    return [
        f"{escalado.consultas} consultas, cada una contra las muestras de las otras "
        f"personas. Plantillas de hoy (mediana): {escalado.actuales}; todas: "
        f"{escalado.todas}.",
        "",
        _tabla(
            ["medida", "n", *cab_q],
            [
                ["extracción + remuestreo (ms)", str(escalado.extraccion_ms.n), *_q(escalado.extraccion_ms, 2)],
                ["una comparación DTW (ms)", str(escalado.comparacion_ms.n), *_q(escalado.comparacion_ms, 3)],
            ],
        ),
        "",
        _tabla(
            ["plantillas", "n", *[f"ms {c}" for c in cab_q]],
            [[str(p.plantillas), str(p.ms.n), *_q(p.ms, 2)] for p in escalado.puntos],
        ),
        "",
        f"Ajuste: t = {escalado.a_ms:.2f} + {escalado.b_ms:.4f} · N ms (R² {r2}). "
        f"Proyección: {proyeccion(escalado.actuales)} ms con las de hoy, "
        f"{proyeccion(escalado.todas)} ms con todas, {proyeccion(2 * escalado.todas)} ms "
        f"con el doble de dataset y {proyeccion(5 * escalado.todas)} ms con cinco veces.",
        "",
        "Es Python. En el navegador cambia la constante, no la pendiente: "
        "O(N · T_ref · (2r+1) · 45).",
    ]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `PY -m pytest tests/test_latency.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/lsm/latency.py tests/test_latency.py
git commit -m "feat(latencia): benchmark del escalado del DTW con ajuste lineal

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 9: `lsm-demo latencia` y su documentación

**Files:**
- Create: `src/lsm/cli/latencia.py`
- Modify: `src/lsm/cli/demo.py` (subcomando en `_build_parser`; despacho en `main`; `calentar` sale de `_sesion_en_vivo` a nivel de módulo)
- Modify: `docs/COMO-PROBAR.md` (sección 6.4 nueva tras la 6.3)
- Test: `tests/test_cli_latencia.py` (nuevo); `tests/test_tracking_diagnostics.py` debe seguir pasando sin cambios

**Interfaces:**
- Consumes: todo lo anterior; `demo.Sesion`, `demo.aplicar_evento`,
  `demo.cargar_registro`, `demo._version`, `tracking_diagnostics.GuidedSession`,
  `TrackingRecorder`.
- Produces: `demo.calentar(camera, detector, sesion, config, ventana) -> float`;
  `latencia.PedidoLatencia`; `latencia.sesion_pedida(args, config) -> PedidoLatencia | str`;
  `latencia.ClasificadorMedido`; `latencia.correr(config, args) -> int`;
  `latencia.sesion_en_vivo(config, registro, pedido, *, mano) -> int`.

- [ ] **Step 1: Extraer `calentar` sin cambiar nada**

En `src/lsm/cli/demo.py`, mover la función anidada `calentar` (líneas
~1227-1279) a nivel de módulo, justo antes de `def _sesion_en_vivo(`, con esta
firma y los imports diferidos dentro (el cuerpo es el mismo; `ventana` y
`sesion` pasan a parámetros):

```python
def calentar(
    camera: Camera,
    detector: HandDetector,
    sesion: Sesion,
    config: Config,
    ventana: str,
) -> float:
    """Mide la tasa ANTES de arrancar la máquina de estados.

    (docstring actual, sin cambios)
    """
    import cv2

    from lsm.io.preview import draw_demo_hud, draw_landmarks

    for _ in range(config.telemetry.warmup_discard_frames):
        camera.read()
        cv2.waitKey(1)
    ...  # el resto del cuerpo actual, idéntico
```

y en `_sesion_en_vivo` la llamada pasa a
`sesion.fps = calentar(camera, detector, sesion, config, ventana)`. **Importante:**
`draw_landmarks` y `draw_demo_hud` se importan dentro de la función desde
`lsm.io.preview`, para que el `monkeypatch` de los tests sobre
`preview.draw_*` siga surtiendo efecto.

Run: `PY -m pytest tests/test_tracking_diagnostics.py tests/test_cli_demo.py -q`
Expected: PASS (refactor sin cambios de comportamiento)

- [ ] **Step 2: Write the failing tests** (`tests/test_cli_latencia.py`)

```python
"""`lsm-demo latencia`: el bucle en vivo con cámara, detector y OpenCV falsos."""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

from lsm.cli.demo import _build_parser
from lsm.cli.latencia import PedidoLatencia, sesion_pedida
from lsm.config import Config
from lsm.synthetic import canonical_hand, to_frame, translated
from lsm.types import FrameSlot, Handedness, InvalidFrame, InvalidReason, Prediction, RawFrame, Sequence

CONFIG = Config()
SIN_MANO = InvalidFrame(reason=InvalidReason.NO_HAND)


def _args(*argv: str) -> object:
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
        translated(canonical_hand(), x, 400.0), width=1280, height=720,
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
            bgr=None, rgb=None, width=1280, height=720, mean_luminance=0.3,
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


def test_una_sesion_en_vivo_escribe_reporte_y_crudos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
    monkeypatch.setitem(__import__("sys").modules, "cv2", cv2_falso)
    monkeypatch.setattr(preview, "draw_demo_hud", lambda *_a: None)
    monkeypatch.setattr(preview, "draw_landmarks", lambda *_a, **_k: None)
    camara = _CamaraFalsa()
    monkeypatch.setattr(camera_io.Camera, "from_config", lambda *_a, **_k: camara)
    reloj = types.SimpleNamespace(perf_counter=lambda: camara.reloj)
    monkeypatch.setattr(demo, "time", reloj)
    monkeypatch.setattr(latencia, "time", reloj)
    monkeypatch.setattr(latencia, "build_detector", lambda _c, **_k: _DetectorFalso(slots))
    monkeypatch.setattr(demo, "build_detector", lambda _c, **_k: _DetectorFalso(slots))

    salida = tmp_path / "latencia.md"
    pedido = sesion_pedida(
        _args("latencia", "--letras", "A", "--repeticiones", "1", "--sin-escalado",
              "--salida", str(salida), "--crudos", str(tmp_path / "crudos")),
        CONFIG,
    )
    assert isinstance(pedido, PedidoLatencia)

    codigo = latencia.sesion_en_vivo(
        CONFIG, ClassifierRegistry(static=_KnnFalso()), pedido, mano=Handedness.RIGHT  # type: ignore[arg-type]
    )

    assert codigo == 0
    texto = salida.read_text(encoding="utf-8")
    assert "## 1. Total" in texto
    assert "| estáticas | 1 |" in texto
    assert "omitido: --sin-escalado" in texto
    (carpeta,) = (tmp_path / "crudos").iterdir()
    cuadros = [json.loads(x) for x in (carpeta / "cuadros.jsonl").read_text(encoding="utf-8").splitlines()]
    assert cuadros[0]["driver_ms"] is not None
    assert (carpeta / "eventos.jsonl").exists()
    assert (carpeta / "llamadas.jsonl").exists()
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `PY -m pytest tests/test_cli_latencia.py -q`
Expected: FAIL con `ModuleNotFoundError: No module named 'lsm.cli.latencia'`

- [ ] **Step 4: Write the implementation**

En `demo._build_parser`, antes de `# También aquí, para que `diagnosticar --mano...`:

```python
    medicion = subcomandos.add_parser(
        "latencia",
        help=(
            "sesión guiada que mide el desglose de la latencia percibida "
            "(fin de seña → letra) y escribe el reporte"
        ),
    )
    medicion.add_argument(
        "--letras",
        default=None,
        help="letras separadas por comas (por defecto: latency.letters)",
    )
    medicion.add_argument(
        "--repeticiones",
        type=int,
        default=None,
        help="repeticiones por letra (por defecto: latency.repetitions)",
    )
    medicion.add_argument(
        "--salida",
        type=Path,
        default=None,
        help="el reporte (por defecto: data/diagnostico/latencia-<fecha>.md)",
    )
    medicion.add_argument(
        "--crudos",
        type=Path,
        default=DEFAULT_DIAGNOSTIC_DIR,
        help="dónde escribir los datos crudos (carpeta latencia-<fecha>/)",
    )
    medicion.add_argument(
        "--sin-escalado",
        action="store_true",
        dest="sin_escalado",
        help="no correr el benchmark del DTW al final",
    )
    medicion.add_argument(
        "--raiz",
        type=Path,
        default=Path("data/raw"),
        help="dataset para el benchmark del DTW",
    )
    medicion.add_argument(
        "--mano", choices=sorted(MANOS), default=argparse.SUPPRESS, help=AYUDA_MANO
    )
```

En `demo.main`, tras el despacho de `medir-camara`:

```python
    if getattr(args, "comando", None) == "latencia":
        from lsm.cli import latencia

        return latencia.correr(config, args)
```

`src/lsm/cli/latencia.py`:

```python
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
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from lsm.classifiers.dynamic_dtw import DynamicDtwClassifier, dynamic_rows
from lsm.classifiers.registry import ClassifierRegistry
from lsm.cli import MANOS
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
from lsm.segmentation import SEGMENTATION_SPEC_VERSION, FrameThresholds, run_segmentation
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
_SALIR = frozenset({ord("q"), 27})
_BORRAR = frozenset({8, 127})
_SIGUIENTE = 32


@dataclass(frozen=True, slots=True)
class PedidoLatencia:
    guiada: GuidedSession
    salida: Path | None
    crudos: Path
    escalado: bool
    raiz: Path


def sesion_pedida(args: argparse.Namespace, config: Config) -> PedidoLatencia | str:
    """La sesión que pidieron los argumentos, o el error que hay que imprimir."""
    repeticiones = args.repeticiones or config.latency.repetitions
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
    (`plantillas_comparadas`): contarlas aquí costaría una extracción más
    dentro del tiempo de la segmentación y la máquina saldría más lenta.
    """

    registro: ClassifierRegistry
    sonda: Sonda
    reloj: Callable[[], float]
    cuadro_actual: Callable[[], int]
    crudas: list[tuple[int, WindowOrigin, float, Sequence]] = field(default_factory=list)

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
            if origen is WindowOrigin.DYNAMIC and isinstance(dinamico, DynamicDtwClassifier):
                if dynamic_rows(secuencia, dinamico.config) is not None:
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
        registro=registro, sonda=sonda, reloj=reloj, cuadro_actual=lambda: len(cuadros) - 1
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
                        cuadros[-1] = replace(
                            cuadros[-1],
                            segmentacion_fin_ms=inicio,
                            sub_ms={k.value: v * 1000.0 for k, v in sonda.cerrar().items()},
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
                        detector_ms=float(getattr(detector, "timestamp_ms", len(cuadros))),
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
        print(f"falta una dependencia de captura: {error.name} (make setup-capture)")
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
    escalado = _escalado(config, pedido)
    marca = now().strftime("%Y-%m-%d-%H%M%S")
    metadata = _metadatos(config, registro, guiada, fps, backend, bufer, reloj)
    texto = render_reporte(metadata, desglose, cuadros, llamadas, edad, escalado, config, fps)

    salida = pedido.salida or DEFAULT_DIAGNOSTIC_DIR / f"latencia-{marca}.md"
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(texto, encoding="utf-8")
    carpeta = pedido.crudos / f"latencia-{marca}"
    carpeta.mkdir(parents=True, exist_ok=True)
    for nombre, filas in (("cuadros", cuadros), ("eventos", eventos), ("llamadas", llamadas)):
        (carpeta / f"{nombre}.jsonl").write_text(
            "".join(json.dumps(asdict(f), ensure_ascii=False) + "\n" for f in filas),
            encoding="utf-8",
        )
    for aviso in avisos(desglose, edad, config, fps):
        print(aviso)
    print(f"reporte escrito en {salida}; datos crudos en {carpeta}")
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
    return escalado if escalado is not None else f"omitido: sin trazos dinámicos en {pedido.raiz}"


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
        "repeticiones descartadas": ", ".join(f"{a}#{n}" for a, n in guiada.discarded) or "ninguna",
        "FEATURE_SPEC_VERSION": FEATURE_SPEC_VERSION,
        "SEGMENTATION_SPEC_VERSION": SEGMENTATION_SPEC_VERSION,
        "plantillas DTW": len(dinamico.templates) if isinstance(dinamico, DynamicDtwClassifier) else "sin modelo dinámico",
        "sobrecosto de la sonda": f"~{llamada_us:.2f} µs por llamada al reloj, ~8 llamadas por cuadro",
        "capture": json.dumps(config.capture.model_dump(mode="json"), ensure_ascii=False),
        "segmentation (ms)": json.dumps(config.segmentation.model_dump(mode="json"), ensure_ascii=False),
        "segmentation (cuadros a la tasa medida)": json.dumps(asdict(umbrales), ensure_ascii=False),
        "dtw": json.dumps(config.dtw.model_dump(mode="json"), ensure_ascii=False),
        "smoothing": json.dumps(config.smoothing.model_dump(mode="json"), ensure_ascii=False),
        "plausibility": json.dumps(config.plausibility.model_dump(mode="json"), ensure_ascii=False),
        "latency": json.dumps(config.latency.model_dump(mode="json"), ensure_ascii=False),
    }
```

`docs/COMO-PROBAR.md`, nueva sección tras la 6.3 (antes del `---` que precede
a «## 7. Texto a señas»):

````markdown
### 6.4 Desglose de la latencia percibida 📷

Para un trabajo de investigación: cuánto tarda cada letra desde que la mano
termina la seña hasta que aparece en pantalla, por etapa, separando cómputo de
espera por diseño (ADR 0036). Sesión guiada como `diagnosticar`: **ESPACIO**
cuando la letra salió (o no va a salir), **BACKSPACE** para rehacer la
repetición anterior, **q** para terminar antes.

```powershell
& $HOME\lsm-win\Scripts\python.exe -m lsm.cli.demo latencia --mano derecha --salida docs/latencia-desglose.md
```

Por defecto pide `latency.letters` (seis dinámicas con plantilla y seis
estáticas) `latency.repetitions` veces. Al terminar corre el benchmark del DTW
sobre `data/raw` (`--sin-escalado` lo salta). Escribe el reporte en `--salida`
(por defecto `data/diagnostico/latencia-<fecha>.md`) y los datos crudos en
`data/diagnostico/latencia-<fecha>/` (`cuadros.jsonl`, `eventos.jsonl`,
`llamadas.jsonl`).

Cómo leerlo:

| Componente | Qué es |
|---|---|
| A | Edad del cuadro de fin: exceso sobre el cuadro más fresco (cola en el búfer). La base del sensor no se mide. |
| B | Espera por diseño, por causa: estabilidad, acumulación, cooldown de rechazo, cerrojo, reposo de cierre, hueco sostenido. |
| C | Cómputo del cuadro que emite: detección, registro, preview (se dibuja antes de segmentar) y segmentación con sus subetapas. |
| D | El cuadro siguiente hasta `imshow`: la letra aparece un cuadro después. |

**Si el reporte empieza con un AVISO sobre B de dinámicas, no cites los
números**: B debería quedar cerca de `motion_confirm_low_ms` más el retraso de
la ventana de cierre, y si no, el fin de seña o el cierre no miden lo que se
cree.

`proc` en el HUD está en **fps**, no en ms: `proc 39.7` son ~25 ms de
procesamiento por cuadro. La sección 5 del reporte dice si aun así se
acumulan cuadros en el búfer.
````

- [ ] **Step 5: Run tests to verify they pass**

Run: `PY -m pytest tests/test_cli_latencia.py tests/test_cli_demo.py tests/test_tracking_diagnostics.py -q`
Expected: PASS. Si el test en vivo no produce `| estáticas | 1 |`, imprime
`desglose.sin_letra / sin_fin` y los eventos: lo normal es que falte ESPACIO
(aquí no hace falta: la única repetición dura hasta `q`) o que la mano falsa no
llegue a STABLE con la configuración de fábrica (súbele los cuadros quietos).

- [ ] **Step 6: Commit**

```bash
git add src/lsm/cli/latencia.py src/lsm/cli/demo.py docs/COMO-PROBAR.md tests/test_cli_latencia.py
git commit -m "feat(demo): lsm-demo latencia escribe el desglose de la latencia percibida

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 10: Verificación completa

**Files:** ninguno nuevo (arreglos que la verificación pida).

- [ ] **Step 1: Lint, tipos y suite**

Run: `wsl -d Ubuntu -- bash -lc 'cd ~/mipaxtli && .venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/python -m mypy && .venv/bin/python -m pytest -q'`
Expected: todo en verde. Arregla lo que ruff/mypy marquen (líneas largas de
los bloques de tablas: `ruff format` las parte) y vuelve a correr.

- [ ] **Step 2: Comprobar el benchmark sobre el dataset real (WSL, sin cámara)**

Escribe con la herramienta Write, en el scratchpad de la sesión (no en el
repo), un `escalado.py`:

```python
from pathlib import Path

from lsm.cli.latencia import PedidoLatencia, _escalado
from lsm.config import load_config
from lsm.latency import render_escalado
from lsm.tracking_diagnostics import GuidedSession

config = load_config("config.yaml")
pedido = PedidoLatencia(
    GuidedSession(letters=("A",), repetitions=1), None, Path("/tmp"), True, Path("data/raw")
)
resultado = _escalado(config, pedido)
print(resultado if isinstance(resultado, str) else "\n".join(render_escalado(resultado, ["p50", "p90"])))
```

Run: `wsl -d Ubuntu -- bash -lc 'cd ~/mipaxtli && .venv/bin/python <ruta del scratchpad vista desde WSL>/escalado.py'`
(la ruta de Windows `C:\Users\...` es `/mnt/c/Users/...` desde WSL)
Expected: tabla con plantillas de hoy ≈ 54 por consulta (o las que diga el
ADR 0035 para los firmantes restantes) y un R² cercano a 1. Este número es de
WSL; el que vale para el reporte es el de la sesión en Windows.

- [ ] **Step 3: Commit de arreglos (si los hubo)**

```bash
git add -A src tests docs
git commit -m "chore(latencia): arreglos de lint y tipos

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
