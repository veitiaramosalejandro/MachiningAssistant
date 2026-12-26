Voy a aterrizarlo sobre el estado real del repositorio: qué datos reales existen, qué etiquetas puede usar hoy el entrenamiento, qué parte del socket ya está preparada y qué falta para pasar de una demo a una prueba industrial controlada. No voy a inventar métricas ni asumir que los datos sintéticos sirven como validación.

El repositorio sí tiene una base para empezar: no debemos tirar todo. Hay 23 grabaciones y 437 ventanas de audio de 5 s; el problema es que el dataset actual etiqueta el audio original como `Excellent` por convención sintética, aunque también conserva `quality_score` anotado. La solución real es entrenar y validar usando ese `quality_score` como objetivo independiente, no usar `cnn-quality-demo.pt`.

Sí se puede resolver, pero el primer paso es aceptar que `cnn-quality-demo.pt` no debe usarse como modelo real. Debe quedar únicamente como demo técnica.

El repositorio ya contiene material útil:

- 23 grabaciones.
- 437 ventanas de audio de 5 segundos.
- 421 ventanas activas en `train`, `val` y `test`.
- Audio real (`is_synthetic_signal=false`).
- Pero el dataset actual etiqueta todas las señales como `Excellent` por convención sintética; no está entrenado con el `quality_score` anotado. Esto aparece en [dataset_summary.json](/D:/proyecto/source/repos/MachiningAssistant/runs/rtsp/training_data/segments_5s_v7_final/dataset_summary.json) y [segments.csv](/D:/proyecto/source/repos/MachiningAssistant/runs/rtsp/training_data/segments_5s_v7_final/segments.csv).

La solución correcta sería esta:

1. Definir qué significa realmente cada `quality_score`

Antes de entrenar hay que confirmar con el responsable del proceso:

- Qué significa calidad 1, 2, 3, 4 y 5.
- Quién asignó cada valor.
- Si la etiqueta corresponde a la ventana completa de 5 segundos.
- Qué resultado físico se utilizó: inspección dimensional, acabado superficial, pieza rechazada, rotura de herramienta, etc.

Sin esta definición, el modelo solo aprendería anotaciones ambiguas.

2. Rehacer el dataset con etiquetas reales

El entrenamiento debe usar:

```text
segments.csv → quality_score
```

y no:

```text
samples.csv → label sintética
```

El propio proyecto ya contempla esta modalidad:

```powershell
python tools/check_dataset.py `
  --data-dir runs\rtsp\training_data\segments_5s_v7_final `
  --target recorded
```

Después, el entrenamiento real sería conceptualmente:

```powershell
python main.py --mode train `
  --task classification `
  --model cnn `
  --with-context `
  --context-data-dir runs\rtsp\training_data\raw `
  --quality-target recorded `
  --csv runs\rtsp\training_data\segments_5s_v7_final\segments.csv `
  --epochs 1 `
  --device cpu `
  --output-dir runs\real_quality
```

Una época solo comprobaría que el flujo funciona. No sería todavía un modelo válido.

3. Separar clasificación de recomendaciones

Primero entrenaría únicamente:

```text
audio + contexto CNC → clasificación de calidad
```

No activaría todavía recomendaciones de spindle/feed.

Los valores de override registrados son acciones observadas del operador, pero no demuestran que sean los valores óptimos. Entrenar directamente con ellos podría enseñar al modelo a imitar decisiones humanas, no a mejorar el mecanizado.

La recomendación de ajustes requeriría posteriormente una segunda fase con objetivos medibles, por ejemplo:

```text
ajuste aplicado → resultado de calidad medido
```

hasta poder aprender qué ajuste mejora realmente el resultado.

4. Validar fuera de las grabaciones de entrenamiento

La separación debe hacerse por grabación, máquina, pieza o trabajo completo; nunca mezclando ventanas del mismo trabajo entre `train` y `test`.

Las métricas mínimas serían:

- matriz de confusión;
- precision, recall y F1 por clase;
- rendimiento por máquina y por tipo de operación;
- calibración de confianza;
- estabilidad de la predicción entre ventanas consecutivas;
- falsos negativos en las clases peligrosas;
- latencia y pérdida de ventanas en el socket.

El propio código bloquea la promoción si faltan clases en algún split, si las puntuaciones no están calibradas o si no existe validación en máquinas reales ([socket_training_coordinator.py:270-298](/D:/proyecto/source/repos/MachiningAssistant/Integration/socket_training_coordinator.py:270)).

El último entrenamiento existente produjo aproximadamente `macro-F1=0,017` en validación y `0,0067` en test, con `scores_calibrated=false` y `validated_for_real_machine_faults=false` ([metrics.json](/D:/proyecto/source/repos/MachiningAssistant/runs/rtsp/training_data/multitask_20261222/train/2026-12-22_10-57-30_026313/classification/cnn/metrics.json)). Por tanto, no debe promocionarse.

5. Probar primero en modo sombra

El nuevo checkpoint se conectaría a `machining_monitor_socket.py`, pero solo para:

- recibir audio y contexto;
- generar predicciones;
- guardar resultados;
- compararlos después con la inspección real.

No debería enviar ni ejecutar ajustes automáticos en la CNC.

Además, el socket actual exige un checkpoint multitarea con salidas de calidad y overrides ([socket_training_bridge.py:282-297](/D:/proyecto/source/repos/MachiningAssistant/Integration/socket_training_bridge.py:282)). Para una primera fase real de clasificación, sería más seguro permitir un checkpoint de calidad sin cabeza de overrides y marcar la respuesta como:

```text
diagnostic_only = true
```

Así podemos validar la calidad real antes de construir recomendaciones.

En resumen:

```text
cnn-quality-demo.pt
        ↓
solo demo y prueba técnica

grabaciones reales + quality_score validado
        ↓
nuevo checkpoint real de clasificación

validación offline por máquina/trabajo
        ↓
prueba shadow en el socket

validación con inspección humana
        ↓
posible recomendación de ajustes

validación física de los ajustes
        ↓
automatización controlada
```

El siguiente paso concreto es confirmar el significado de los `quality_score` del dataset actual. Una vez confirmado, se puede preparar el primer entrenamiento real con `--quality-target recorded` y evaluar el checkpoint sin tocar todavía el control de la máquina.

