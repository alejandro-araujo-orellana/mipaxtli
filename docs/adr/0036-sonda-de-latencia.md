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
