# Desglose de la latencia percibida

- **fecha**: 2026-10-01T00:13:43.594471-06:00
- **commit**: 7017755c49c62607b170ce806f7691548228e766
- **máquina**: Windows-11-10.0.26200-SP0 · Python 3.13.4
- **opencv**: 5.0.0.93
- **mediapipe**: 1.0.1
- **cámara (backend)**: MSMF
- **CAP_PROP_BUFFERSIZE**: 1
- **fps medidos al arrancar**: 24.9
- **letras**: A B C E I O J K ENIE Q X Z
- **repeticiones por letra**: 5
- **repeticiones descartadas**: B#1, A#5, X#4
- **FEATURE_SPEC_VERSION**: 4
- **SEGMENTATION_SPEC_VERSION**: 8
- **plantillas DTW**: 54
- **sobrecosto de la sonda**: ~0.05 µs por llamada al reloj, ~8 llamadas por cuadro
- **capture**: {"camera_index": 0, "frame_width": 1280, "frame_height": 720, "camera_fps": 30, "fourcc": null, "exposure": -5.0, "backend": "auto", "drop_duplicate_frames": true, "max_consecutive_duplicates": 10, "duplicate_thumbnail_px": 32, "preview_mirror": true, "static_frames": 24, "dynamic_min_frames": 12, "dynamic_max_ms": 6000.0, "min_trajectory_arc": 0.8, "target_samples_per_label": 20, "calibration_frames": 15}
- **segmentation (ms)**: {"buffer_ms": 800.0, "min_detection_score": 0.5, "velocity_threshold_per_s": 0.55, "velocity_window_ms": 100.0, "closing_window_ms": 150.0, "stable_ms": 167.0, "min_confidence": 0.6, "high_confidence": 0.82, "emit_cooldown_ms": 400.0, "reject_cooldown_ms": 133.0, "missing_to_idle_ms": 267.0, "motion_threshold_per_s": 0.6, "motion_min_ms": 333.0, "motion_confirm_low_ms": 667.0, "motion_exhausted_ms": 1000.0, "dynamic_max_gap_ms": 200.0, "tracking_max_gap_ms": 200.0, "stable_max_gap_ms": 100.0, "dynamic_max_interpolated_fraction": 0.25, "rejected_stroke_final_poses": {"J": "I", "K": "P", "ENIE": "N"}, "final_pose_lock_min_stroke_ms": 1000.0, "motion_max_ms": 4000.0}
- **segmentation (cuadros a la tasa medida)**: {"fps": 24.88599931091918, "buffer_size": 20, "stable_frames": 4, "emit_cooldown_frames": 10, "reject_cooldown_frames": 3, "missing_frames_to_idle": 7, "motion_min_frames": 8, "motion_confirm_low_frames": 17, "motion_max_frames": 100, "velocity_threshold": 0.02210078016672924, "motion_threshold": 0.024109942000068257, "velocity_window_frames": 2, "closing_window_frames": 4, "motion_exhausted_frames": 25, "final_pose_lock_min_frames": 25}
- **dtw**: {"band_radius": 6, "min_source_frames": 4, "max_distance": 6.0, "templates_per_signer": 3}
- **smoothing**: {"enabled": true, "min_cutoff": 0.5, "beta": 1.0, "d_cutoff": 2.0}
- **plausibility**: {"enabled": true, "bone_max_deviation": 0.45, "bone_reference_frames": 15, "max_mcp_dorsal_deg": null, "max_palm_speed_per_s": 30.0, "reset_after_ms": 100.0}
- **latency**: {"letters": ["A", "B", "C", "E", "I", "O", "J", "K", "ENIE", "Q", "X", "Z"], "repetitions": 5, "percentiles": [0.5, 0.9], "fast_read_fraction": 0.25, "dynamic_wait_tolerance_ms": 80.0, "scaling_repeats": 3, "scaling_sizes": [1, 10, 25, 50, 100, 200], "scaling_queries": 20}

> AVISO: la mediana de B de dinámicas es 1150 ms y lo esperado es 763 ms (tolerancia 80 ms). Revisar antes de citar: el fin de seña o el cierre no miden lo que se cree.

## 1. Total: fin de seña → letra en pantalla (ms)

A = edad del cuadro de fin; B = espera por diseño; C = cómputo del cuadro que emite (incluye su preview, que se dibuja antes de segmentar); D = el cuadro siguiente hasta `imshow`. A + B + C + D = total.

| clase | n | total p50 | total p90 | A p50 | A p90 | B p50 | B p90 | C p50 | C p90 | D p50 | D p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| estáticas | 30 | 389.0 | 1285.9 | 58.1 | 78.0 | 241.2 | 1152.9 | 22.6 | 23.3 | 61.4 | 65.6 |
| dinámicas | 21 | 1284.9 | 1363.9 | 54.8 | 72.2 | 1149.7 | 1215.7 | 58.3 | 60.1 | 28.5 | 30.5 |

Sin letra: 9 · letra equivocada: 9 · sin fin ubicable o sesión cortada: 0.

### C y D por etapa, en el cuadro que emite (ms)

| etapa | estáticas p50 | estáticas p90 | dinámicas p50 | dinámicas p90 |
|---|---|---|---|---|
| C · deteccion | 17.35 | 17.72 | 17.47 | 19.04 |
| C · registro | 0.23 | 0.25 | 0.24 | 0.31 |
| C · dibujo | 1.36 | 1.47 | 1.45 | 1.54 |
| C · presentacion | 1.84 | 1.93 | 1.84 | 1.97 |
| C · segmentacion | 1.46 | 2.40 | 36.94 | 38.68 |
| C ·   plausibilidad | 0.10 | 0.10 | 0.10 | 0.10 |
| C ·   one_euro | 0.07 | 0.08 | 0.07 | 0.08 |
| C ·   relleno | 0.00 | 0.00 | 0.00 | 0.00 |
| C ·   features | 0.80 | 1.40 | 0.78 | 0.82 |
| C ·   clasificacion | 0.35 | 0.71 | 35.85 | 37.55 |
| C ·   maquina | 0.13 | 0.14 | 0.18 | 0.20 |
| D · camara | 40.54 | 44.89 | 7.67 | 8.72 |
| D · deteccion | 17.22 | 17.73 | 17.31 | 18.64 |
| D · registro | 0.24 | 0.26 | 0.24 | 0.27 |
| D · dibujo | 1.39 | 1.47 | 1.47 | 1.55 |
| D · presentacion | 1.83 | 1.94 | 1.85 | 1.96 |

## 2. Espera por diseño (B), por causa

Valor esperado de B en dinámicas: 763 ms (`motion_confirm_low_ms` + retraso de la ventana de cierre, a la tasa medida).

| clase | causa | n | ms p50 | ms p90 | cuadros p50 | cuadros p90 | nominal |
|---|---|---|---|---|---|---|---|
| estáticas | estabilidad | 30 | 239.9 | 1095.6 | 4 | 18 | 167 ms (4 c) |
| estáticas | acumulacion | 5 | 897.5 | 913.6 | 15 | 15 | hasta 19 c de ventana |
| estáticas | cooldown_rechazo | 1 | 2634.7 | 2634.7 | 44 | 44 | 133 ms (3 c) |
| estáticas | limitados por cómputo | 325 | 2 % |  |  |  | lectura < fast_read_fraction × intervalo |
| dinámicas | reposo_de_cierre | 21 | 1149.7 | 1215.7 | 19 | 20 | 763 ms |
| dinámicas | limitados por cómputo | 303 | 0 % |  |  |  | lectura < fast_read_fraction × intervalo |

## 3. Cómputo por etapa, por cuadro (ms)

Las subetapas (sangradas) están dentro de `segmentacion`; `maquina` es el residuo e incluye el consumo de eventos de la demo.

| etapa | estáticas p50 | estáticas p90 | dinámicas p50 | dinámicas p90 |
|---|---|---|---|---|
| camara | 39.27 | 50.60 | 41.04 | 46.97 |
| deteccion | 12.12 | 17.93 | 17.29 | 18.88 |
| registro | 0.08 | 0.24 | 0.24 | 0.26 |
| dibujo | 1.30 | 1.60 | 1.42 | 1.54 |
| presentacion | 1.84 | 2.66 | 1.84 | 1.94 |
| segmentacion | 0.03 | 1.57 | 1.03 | 1.66 |
|   plausibilidad | 0.00 | 0.10 | 0.09 | 0.10 |
|   one_euro | 0.00 | 0.07 | 0.07 | 0.08 |
|   relleno | 0.00 | 0.00 | 0.00 | 0.00 |
|   features | 0.00 | 1.12 | 0.79 | 1.36 |
|   clasificacion | 0.00 | 0.00 | 0.00 | 0.00 |
|   maquina | 0.03 | 0.08 | 0.07 | 0.08 |

## 4. Clasificación

| medida | n | p50 | p90 |
|---|---|---|---|
| kNN: ms por llamada | 347 | 0.69 | 0.74 |
| kNN: llamadas por letra | 30 | 1 | 18 |
| DTW: ms por trazo | 51 | 35.42 | 36.75 |
| DTW: plantillas comparadas | 51 | 54 | 54 |

## 5. Edad del cuadro y búfer

| medida | n | p50 | p90 | máx |
|---|---|---|---|---|
| edad (exceso sobre el más fresco, ms) | 7836 | 57.4 | 78.2 | 135.9 |
| búfer efectivo (cuadros) | 7836 | 1 | 1 | 2 |

Intervalo del driver: 66.7 ms.
Lecturas que encontraron el cuadro ya en cola: 2 %.

## 6. Escalado del DTW

20 consultas, cada una contra las muestras de las otras personas. Plantillas de hoy (mediana): 36; todas: 458.

| medida | n | p50 | p90 |
|---|---|---|---|
| extracción + remuestreo (ms) | 706 | 2.00 | 4.64 |
| una comparación DTW (ms) | 4000 | 0.713 | 1.898 |

| plantillas | n | ms p50 | ms p90 |
|---|---|---|---|
| 1 | 60 | 0.74 | 2.02 |
| 10 | 60 | 7.24 | 14.66 |
| 25 | 60 | 22.15 | 34.45 |
| 36 | 60 | 31.63 | 45.61 |
| 50 | 60 | 43.01 | 59.21 |
| 100 | 60 | 86.96 | 116.79 |
| 200 | 60 | 188.99 | 222.43 |
| 415 | 27 | 385.94 | 418.92 |
| 458 | 21 | 416.10 | 516.01 |
| 539 | 12 | 483.61 | 521.93 |

Ajuste: t = -0.12 + 0.9351 · N ms (R² 0.982). Proyección: 33.5 ms con las de hoy, 428.2 ms con todas, 856.5 ms con el doble de dataset y 2141.3 ms con cinco veces.

Es Python. En el navegador cambia la constante, no la pendiente: O(N · T_ref · (2r+1) · 45).

## 7. Lo que no se mide

- La latencia del sensor y del USB antes de que `read()` devuelva el cuadro: la edad (A) es el exceso sobre el cuadro más fresco, no la absoluta.
- El refresco de pantalla y el compositor después de `imshow`.
