# ADR 0037 — Cambiar de mano en la demo sin cerrar la sesión

- **Estado:** aceptada e implementada, 2026-11-30.
- **Relacionadas:** ADR 0017 (mano declarada; esta enmienda su «para cambiar de
  mano se abre otra sesión» **solo en la demo**), ADR 0004 (contrato de
  segmentación), ADR 0013 (la ventana mezclada).

## Contexto

Desde el ADR 0017 la mano que canoniza el paso 2 de `feature-spec.md` es la que
declara quien firma con `--mano`, y para cambiarla había que cerrar la demo y
abrirla otra vez. Para probar el reconocimiento con las dos manos eso es una
fricción sin motivo: el modelo ya es el mismo para las dos, porque el paso 2 lleva
la izquierda a la geometría de la derecha.

Lo que **no** se puede hacer es cambiar la etiqueta y seguir como si nada. Varias
piezas guardan cuadros, o algo derivado de ellos, entre un cuadro y el siguiente:

- el buffer circular y la ventana estable de `run_segmentation`;
- el trazo del candidato dinámico y sus cerrojos (`pending_repeat`,
  `dynamic_lock`, `final_pose_lock`);
- el relleno de huecos, que exige la misma mano a los dos lados (`gaps.can_bridge`);
- el filtro One Euro y la referencia de huesos de la plausibilidad.

Con los cuadros de una mano canonizados de una forma y los de la otra de la
contraria, cualquiera de esas piezas mezclaría dos geometrías espejadas: es el
mismo fallo que el ADR 0017 midió con la etiqueta de MediaPipe por cuadro, solo
que provocado a mano.

## Decisión

- **Tecla `m` en `lsm-demo`** (también en `--diagnostico` y `diagnosticar`):
  alterna la mano declarada. El HUD muestra siempre la mano activa y el aviso
  «¿cambiaste de mano?» de la demo apunta a la tecla. El aviso sigue sin cambiar
  la mano por su cuenta: la declaración es de la persona.
- **Cada mano es un tramo, y cada tramo se segmenta con su propio
  `run_segmentation`** (`cli.demo.segmentar_por_tramos`). El corte es idéntico al
  de cerrar y abrir otra sesión: todo el estado del tramo anterior se descarta y
  el nuevo empieza de cero. Lo único que sobrevive es lo que sí debe sobrevivir: el texto escrito,
  la tasa medida, la cámara y el detector abiertos.
- **El núcleo no cambia.** Ni `segmentation.py`, ni `features.py`, ni el
  contrato: no sube `SEGMENTATION_SPEC_VERSION` ni `FEATURE_SPEC_VERSION`.
- **La mano se aplica en la demo, no reabriendo MediaPipe**
  (`hand_check.declare_hand`): reabrirlo perdería el tracking y costaría el
  arranque del modelo. La etiqueta del detector sigue en `detected_handedness`.
- **Los índices de los eventos siguen contando cuadros de la sesión**: el
  diagnóstico los usa para encontrar el registro de cada cuadro. El reporte
  anota las manos en orden (`mano declarada: RIGHT → LEFT`).

## Consecuencias

- Una seña a medias cuando se pulsa `m` se pierde, como si la mano saliera del
  encuadre. Es lo correcto: no hay forma honesta de terminarla con la otra mano.
- Tras cambiar de mano, repetir la misma letra no exige el rebote de las letras
  dobles: el cerrojo se libera, igual que cuando se pierde la mano.
- El `flujo.json` de un diagnóstico con cambio de mano contiene las dos manos.
  Reproducirlo con un solo `run_segmentation` cose los tramos en el cuadro del
  cambio; quien lo reproduzca tiene que partirlo por `handedness`.
- **La captura no cambia**: una sesión de `lsm-capture grabar` sigue siendo de
  una sola mano, porque sus metadatos (`handedness_source`, la calibración) son
  por sesión.
