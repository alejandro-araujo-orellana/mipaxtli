# Desglose de la latencia percibida: sonda, `lsm-demo latencia` y escalado del DTW

- **Fecha:** 2026-09-30
- **Fase:** 5.1 (medición; sin cambios de comportamiento)
- **Producto:** `docs/latencia-desglose.md`, escrito por `lsm-demo latencia` en la
  máquina de la persona usuaria (Windows, cámara real)
- **Depende de:** `SEGMENTATION_SPEC_VERSION = 8`, `capture.exposure = -5` (sondeo
  del 2026-09-30, 25 fps nuevos)
- **ADR:** 0036 (sonda de latencia en la segmentación)

## 1. Qué se pide y qué no

Un desglose de la latencia **percibida** —desde que la mano termina la seña hasta
que la letra aparece en pantalla— para un trabajo de investigación aparte:

1. Por separado para letras estáticas y dinámicas, medido en vivo con una sesión
   guiada por letra, el tiempo de cada etapa: cámara, MediaPipe, preprocesado
   (plausibilidad, One Euro, relleno), features, máquina de estados y
   clasificación (DTW: tiempo por trazo y plantillas comparadas).
2. Cómputo separado de **espera por diseño** (umbrales).
3. p50/p90 por etapa y del total fin de seña → letra.
4. Cómo escala el DTW si se compara contra todas las muestras de entrenamiento.
5. **Edad del cuadro**: tiempo entre la captura y el inicio de su procesamiento,
   y tamaño efectivo del búfer de OpenCV. Solo medir, no corregir.
6. El preview (dibujo de landmarks, texto, barras) como etapa propia.

**Invariante:** con la sonda apagada (`None`) el flujo de eventos de
`run_segmentation` es idéntico al de hoy, cuadro a cuadro. Ningún umbral, ninguna
decisión y ninguna versión de contrato cambian.

**No se mide, y el reporte lo dice:** la latencia del sensor y del USB antes de
que `read()` devuelva el cuadro, y el refresco de pantalla y del compositor.
Ambas necesitarían una referencia externa (cámara de alta velocidad).

## 2. Qué se mide y dónde

### 2.1 Por cuadro, en vivo

| Etapa | Cómo | Núcleo puro |
|---|---|---|
| `camara` (lectura) | `Cronometro` del CLI, alrededor de `camera.read()` | no |
| `deteccion` | `Cronometro`, alrededor de `detector.detect` | no |
| `registro` | `Cronometro`: lo que cuesta registrar el cuadro de la sesión de medición, para que no contamine las demás | no |
| `dibujo` | `Cronometro`: landmarks, HUD, texto y barras | no |
| `presentacion` | `Cronometro`: `imshow` + `waitKey` | no |
| `segmentacion` | `Cronometro`, como hoy: lo que `run_segmentation` tarda en consumir el cuadro | no |
| ├ `plausibilidad` | sonda, alrededor de `filtro.check` en `filter_stream` | parámetro opcional |
| ├ `one_euro` | sonda, alrededor de `suavizado.step` | parámetro opcional |
| ├ `relleno` | sonda, alrededor de `interpolate_frames` | parámetro opcional |
| ├ `features` | sonda, en las dos llamadas a `extract_sequence_features` (buffer y ventana estable) | parámetro opcional |
| ├ `clasificacion` | envoltorio del `classify` inyectado, armado en el CLI; registra origen y plantillas comparadas | no |
| └ `maquina` | **residuo**: `segmentacion` menos las cinco anteriores. Incluye el consumo de eventos de la demo y así se rotula | no |

Las etapas `dibujo` y `presentacion` sustituyen, en esta sesión, a la `preview`
de siempre. `Stage` y `Cronometro` **no cambian** (`Cronometro.cerrar` exige
todas las etapas de `Stage`, y la demo normal no tiene `registro`): la sesión de
latencia guarda marcas absolutas por cuadro (`latency.CuadroMedido`) y las
duraciones se derivan restándolas, así que suman el bucle exacto.

**La sonda** (`telemetry.Sonda`): reloj inyectado, igual que `Cronometro`.
Acumula milisegundos por `SubStage` dentro de un cuadro y se vacía al cerrarlo.
`run_segmentation(..., sonda=None)` y `filter_stream(..., sonda=None)`; con
`None` cada punto de medida es un `if` que no hace nada. Sobrecosto con sonda:
unas ocho llamadas al reloj por cuadro, que el reporte estima y declara.

**DTW por trazo:** tiempo total de `predict` (extracción + remuestreo +
comparaciones) y número de plantillas comparadas. Hoy son todas en cada trazo
clasificable (no hay poda); un trazo que `dynamic_rows` rechaza compara 0. El
reparto extracción / comparaciones sale del benchmark offline (§5).

**kNN:** tiempo por llamada y llamadas por letra (la emisión progresiva
reclasifica en cada cuadro mientras acumula).

### 2.2 Edad del cuadro y búfer

- `CameraFrame` gana `driver_timestamp_ms: float | None`, leído con
  `CAP_PROP_POS_MSEC` justo después de cada `read()` (en `io/camera.py`, que es
  I/O). `None` si el driver da 0, negativo o no avanza.
- El CLI anota `recibido_ms` (`perf_counter`) al volver `read()` y la duración de
  la lectura.
- El reloj del driver y `perf_counter` tienen un desfase desconocido, así que la
  edad que se reporta es el **exceso sobre el cuadro más fresco de la sesión**:
  `edad_i = (recibido_i − driver_i) − min_j(recibido_j − driver_j)`. Es la parte
  que crece si hay cola; la base del sensor queda fuera (§1).
- **Búfer efectivo** del cuadro `i` = `round(edad_i / intervalo_driver)`, con
  `intervalo_driver` la mediana de las diferencias entre marcas consecutivas.
  Se reportan p50/p90 de la edad, la distribución del búfer y su máximo.
- Respaldo sin marca de driver: una lectura que vuelve en menos de
  `latency.fast_read_fraction × intervalo` encontró el cuadro ya en cola; se
  reporta la fracción de lecturas así y el búfer queda «no medible».
- Se anota además `CAP_PROP_BUFFERSIZE` leído de vuelta (MSMF a menudo no lo
  informa: se escribe tal cual).

## 3. El reparto del total

### 3.1 El fin de la seña

- **Dinámica:** el **último cuadro en movimiento**: recorriendo hacia atrás desde
  el cuadro del `WindowDynamic`, el último con velocidad de ventana
  (`velocity_window_ms`, por segundo de reloj real) ≥ `motion_threshold_per_s`.
  Es la misma definición que la latencia de la §5.1 del diagnóstico de tracking
  (`tracking_diagnostics._stroke_latencies`), que se reutiliza en vez de
  reescribirse. **No** el último cuadro de la ventana del trazo: si la ventana
  incluye el reposo que la cerró, ese cuadro ya está después de
  `motion_confirm_low_ms` y B saldría ~0.
- **Estática:** el cuadro en que la mano llegó a la pose: el índice del último
  `WindowStable` del episodio (sin `STABLE → TRACKING` de por medio) menos el
  largo de su ventana. Es el cuadro **anterior** a la ventana: `_stable_window`
  deja fuera el más viejo de los pares estables, que es la llegada; así la
  estabilidad dura los `stable_frames` de su nominal. (Corregido tras la
  revisión final: la primera versión sumaba uno y la estabilidad salía un
  cuadro más corta que su nominal.) No el largo de la ventana emitida, que se recorta
  en `T_max` y con rechazos de por medio daría una llegada falsa.

### 3.2 Los cuatro sumandos

El total medido va de `recibido` del cuadro de fin `f` al final de la
presentación del cuadro `e + 1`, siendo `e` el de la emisión: el HUD dibuja la
letra un cuadro después. A + B + C + D = total, exacto.

| | Componente | Qué es | Tipo |
|---|---|---|---|
| A | Edad del cuadro de fin | exceso de edad de `f` (§2.2); 0 si no medible, y se dice | espera (cola) |
| B | Espera por diseño | `recibido_e − recibido_f`, atribuida cuadro a cuadro (§3.3) | espera |
| C | Cómputo de la emisión | de `recibido_e` al fin de `segmentacion_e`: `deteccion + registro + dibujo + presentacion + segmentacion` (con sus sub-etapas). El bucle dibuja el cuadro **antes** de cederlo a la segmentación, así que el preview de `e` también está en el camino crítico | cómputo |
| D | Hasta la pantalla | `camara + deteccion + registro + dibujo + presentacion` de `e + 1` | mixto, desglosado |

`e` es el cuadro del bucle en que se **consumió** la emisión. Si la máquina
sostuvo un hueco y la emitió con un índice anterior, el tramo entre ese índice
y el cuadro en que se vio es la causa `hueco_sostenido` de B.

### 3.3 Atribución de B

Cada cuadro `f+1 … e` aporta su intervalo `recibido_i − recibido_{i−1}` a una
causa:

- **Estática:** `estabilidad` (hasta completar `stable_frames` desde `f`),
  `acumulacion` (cuadros con `EvidenceAccumulated`), `cooldown_rechazo` (cuadros
  suprimidos tras un `WindowRejected` por baja confianza o ventana inestable),
  `cerrojo` (rechazos `REPEATED_LETTER` o `FINAL_POSE_OF_REJECTED_STROKE` y los
  cuadros que suprimen).
- **Dinámica:** todo B es `reposo_de_cierre`.

Cada causa se reporta en ms de pared, en cuadros y contra su nominal de
`config.yaml`. Además, la fracción de cuadros de B **limitados por cómputo** (su
lectura de cámara volvió en menos de `fast_read_fraction × intervalo`) frente a
los limitados por cámara.

**Valor esperado de B en dinámicas:** `motion_confirm_low_ms` más lo que tarda la
ventana de cierre (`closing_window_ms`, 150 ms) en dejar de ver el movimiento,
redondeado a cuadros a la tasa medida. El reporte lo calcula y, si la mediana
de B de dinámicas se aparta más de `latency.dynamic_wait_tolerance_ms`, escribe
un **AVISO** visible arriba del reporte y en la consola.

### 3.4 Muestras por letra

Dentro de cada repetición de la sesión guiada, la **primera** emisión con la
etiqueta pedida es una muestra de latencia. Emisiones con otra etiqueta y
repeticiones sin letra se cuentan aparte y no aportan latencia.

### 3.5 Qué se reporta

- p50/p90 (los percentiles salen de `latency.percentiles`) de A, B y cada causa
  de B, C con sus sub-etapas, D con sus partes, y el total; estáticas y
  dinámicas por separado; n de cada una.
- p50/p90 por etapa y por cuadro, en cuadros de repeticiones estáticas y
  dinámicas por separado.
- kNN: ms por llamada, llamadas por letra. DTW: ms por trazo, plantillas
  comparadas.
- Edad del cuadro y búfer efectivo (§2.2).

## 4. Comando y salidas

```
lsm-demo latencia [--letras A,B,J] [--repeticiones N] [--mano derecha]
                  [--salida docs/latencia-desglose.md] [--sin-escalado]
```

Reutiliza la sesión guiada de `diagnosticar` (`GuidedSession`: ESPACIO arranca,
BACKSPACE descarta la repetición) sin la prueba de reposo. Por defecto: las
dinámicas con plantilla (sin `DIRECTION_PENDING_LABELS`) y el mismo número de
estáticas, de `latency.letters`; `latency.repetitions` repeticiones.

Sección nueva `latency:` en `config.yaml`, validada con Pydantic: `letters`,
`repetitions`, `percentiles`, `fast_read_fraction`,
`dynamic_wait_tolerance_ms`, `scaling_repeats`, `scaling_sizes`.

Salidas:

1. **Reporte Markdown** en `--salida` (por defecto
   `data/diagnostico/latencia-<fecha>.md`). Encabezado: fecha, commit (y si el
   árbol tenía cambios), secciones de configuración que influyen (`capture`;
   `segmentation` en ms y en cuadros a la tasa medida; `dtw`; `smoothing`;
   `plausibility`; `latency`), modelos (versión, plantillas), máquina (SO, Python,
   OpenCV, MediaPipe, backend, fps medidos, `CAP_PROP_BUFFERSIZE`).
2. **Datos crudos** en `data/diagnostico/latencia-<fecha>/`: `cuadros.jsonl` y
   `eventos.jsonl`, para reanalizar sin repetir la sesión.

## 5. Escalado del DTW

Al final de la sesión (salvo `--sin-escalado`), en la misma máquina y proceso:

- Muestras dinámicas de `data/raw`; cada consulta contra las plantillas de las
  **otras** personas (como leave-one-signer-out: la consulta nunca se encuentra a
  sí misma).
- Por separado: `dynamic_rows` (extracción + remuestreo) y cada `dtw_distance`,
  p50/p90, `latency.scaling_repeats` repeticiones.
- Tiempo por trazo con las plantillas de hoy (`dtw.templates_per_signer`) y con
  todas las muestras (`templates_per_signer = 0`), más los tamaños intermedios de
  `latency.scaling_sizes`.
- Ajuste `t = a + b·N` por mínimos cuadrados, R² como prueba de linealidad, y
  proyección a 2× y 5× el dataset actual.
- Nota: es Python. En el navegador cambia la constante, no la pendiente:
  O(N · T_ref · (2r+1) · 45).

## 6. Archivos

| Archivo | Cambio |
|---|---|
| `src/lsm/telemetry.py` | `SubStage`, `Sonda`; etapas nuevas de `Stage` para la sesión de medición |
| `src/lsm/plausibility.py` | `filter_stream(..., sonda=None)` |
| `src/lsm/segmentation.py` | `run_segmentation(..., sonda=None)` |
| `src/lsm/io/camera.py` | `driver_timestamp_ms`; lectura de `CAP_PROP_BUFFERSIZE` |
| `src/lsm/latency.py` (nuevo, puro) | registros, fin de seña, atribución A/B/C/D, edad y búfer, percentiles, benchmark con reloj inyectado, render |
| `src/lsm/cli/demo.py` | subcomando `latencia`, envoltorio de `classify`, registro, escritura |
| `src/lsm/config.py`, `config.yaml` | sección `latency` |
| `CLAUDE.md` | `latency.py` en la lista de código puro |
| `docs/COMO-PROBAR.md` | el comando nuevo |
| `docs/adr/0036-sonda-de-latencia.md` | la sonda como parámetro del núcleo |

## 7. Pruebas (sin cámara, en `make test`)

1. **Identidad:** el flujo de eventos con sonda y sin ella es igual sobre las
   secuencias sintéticas y los fixtures grabados.
2. **Sonda:** con un reloj guionizado, cada sub-etapa recibe lo que se le
   asignó y el residuo `maquina` es el resto.
3. **Fin de seña dinámica:** en una dinámica guionizada, B es igual a
   `motion_confirm_low_ms` más lo que tarda en cerrar la ventana de 150 ms,
   redondeado a cuadros.
4. **Fin de seña estática:** con rechazo y acumulación de por medio, y con una
   ventana recortada en `T_max`, la llegada sale del `WindowStable`.
5. **Atribución:** A + B + C + D = total; cada cuadro de B en su causa.
6. **Edad y búfer:** marcas de driver sintéticas con cola conocida; respaldo
   sin marca.
7. **Benchmark:** reloj falso, ajuste lineal exacto sobre tiempos guionizados.
8. **Config:** la sección `latency` valida rangos.

## 8. Lo que queda en manos de la persona usuaria

La sesión en vivo. `docs/latencia-desglose.md` sale cuando se corre en Windows:

```powershell
& $HOME\lsm-win\Scripts\python.exe -m lsm.cli.demo latencia --salida docs/latencia-desglose.md
```

Si B de dinámicas no queda cerca del valor esperado (§3.3), el reporte lo avisa
y hay que mirarlo antes de citar los números.
