Actúa como agente sénior de IA, machine learning, Python, sockets, RTSP y arquitectura de software industrial.

OBJETIVO PRINCIPAL

El sistema debe recibir simultáneamente:

1. Streaming de sonido mediante RTSP.
2. Contexto de la máquina CNC mediante el socket de MachiningMonitor.

El audio RTSP y el contexto CNC deben asociarse mediante la misma sesión y una referencia temporal común. El modelo debe trabajar con audio + contexto CNC, usando ventanas completas de audio de cinco segundos.

COMPORTAMIENTO SEGÚN aiMode

aiMode = 0

- No entrenar.
- No ejecutar inferencia.
- No publicar predicciones.
- El socket puede aceptar y registrar la sesión, pero no debe consumir recursos del modelo innecesariamente.

aiMode = 1

- Modo aprendizaje.
- Recibir y persistir audio RTSP y contexto CNC.
- Alinear audio y contexto mediante sessionId, sequence, positionSeconds y la referencia temporal disponible.
- Construir ventanas completas de cinco segundos.
- Asociar a cada ventana la etiqueta qualityClassification recibida del operador.
- Usar como entrada del modelo el audio y el contexto CNC disponible.
- Entrenar después de reunir los datos necesarios, sin bloquear la recepción del socket ni el streaming RTSP.
- El entrenamiento debe ejecutarse en un worker separado.
- Nunca utilizar las predicciones del propio modelo como etiquetas de entrenamiento.
- Nunca inventar valores ausentes del contexto.

aiMode = 2

- Modo inferencia.
- Recibir audio RTSP y contexto CNC en tiempo real.
- Crear ventanas completas de cinco segundos.
- Ejecutar la inferencia en un worker independiente y ordenado por sesión.
- La recepción del socket y del audio nunca debe bloquearse esperando al modelo.
- Publicar una respuesta correlacionada con la sesión y la ventana procesada.

La salida de aiMode = 2 debe incluir:

- qualityClassification
- spindleOverridePercent
- feedOverridePercent
- predictedClassIndex
- predictedLabel
- confidence
- classProbabilities
- sessionId
- ventana temporal o firstFrame/endFrame
- información del modelo utilizado
- indicadores de alineación y de calidad de los datos

CONTRATO DE DATOS

Debes inspeccionar el contrato real que envía MachiningMonitor y no inventar campos.

El contexto CNC debe conservarse completo para auditoría. Si algún campo del contexto también representa un target supervisado, debes separar claramente:

- características de entrada;
- target de calidad;
- target de spindle;
- target de feed;
- valores derivados como adjusted RPM o adjusted feed.

No debe existir fuga de información. Por ejemplo, si spindleOverridePercent es el target que el modelo debe predecir, no puede utilizarse simultáneamente como entrada de la misma ventana sin justificar una política temporal causal.

Las etiquetas de calidad actuales son:
0 = Unclassified
1 = Non-conforming
2 = Deficient
3 = Conforming
4 = Good
5 = Excellent
6 = Off
7 = Empty

Estas etiquetas son asignadas por el operador y corresponden a la calidad percibida del sonido en la ventana completa de cinco segundos. El sistema debe tratar estas etiquetas como datos supervisados reales, no como etiquetas sintéticas.

REQUISITOS DEL MODELO

- No utilizar models/cnn-quality-demo.pt como modelo productivo.
- Ese checkpoint solo puede utilizarse para pruebas técnicas de compatibilidad.
- Crear o entrenar un checkpoint nuevo con datos reales y con la configuración de entrada correcta.
- El checkpoint debe guardar:
  - arquitectura;
  - sample rate;
  - canales;
  - longitud de ventana;
  - nombres e índices de las clases;
  - normalizador;
  - contrato de contexto;
  - targets entrenados;
  - versión del dataset;
  - métricas;
  - si utiliza contexto;
  - si produce salidas de spindle/feed;
  - si las puntuaciones están calibradas;
  - si ha sido validado con datos reales.

El modelo debe trabajar con:

- audio PCM estéreo;
- 44.100 Hz;
- ventana de cinco segundos;
- 220.500 frames válidos;
- padding interno solo cuando la arquitectura lo requiera.

ARQUITECTURA DE EJECUCIÓN

Mantén separados estos componentes:

1. Receptor TLS/TCP del protocolo Analyzer.
2. Worker de recepción RTSP.
3. Persistencia de audio y contexto.
4. Alineación temporal.
5. Worker de entrenamiento.
6. Worker de inferencia.
7. Publicación de resultados.
8. Evaluación y promoción de checkpoints.

El event loop del socket no debe ejecutar directamente operaciones pesadas de PyTorch.

Debe existir una cola por sesión con procesamiento ordenado de ventanas. Las respuestas deben conservar requestId/sessionId y no mezclarse entre máquinas.

ENTRENAMIENTO

El entrenamiento debe:

- usar solo ventanas completas;
- rechazar audio incompleto;
- rechazar contexto no alineado;
- registrar datos faltantes;
- registrar ventanas descartadas y el motivo;
- separar train, validation y test por grabación, máquina o trabajo completo;
- impedir que ventanas del mismo trabajo aparezcan en varios splits;
- guardar manifest inmutable del dataset;
- conservar la trazabilidad hasta el audio, contexto y etiqueta original.

El target de calidad debe proceder de qualityClassification del operador.

Los targets de spindle/feed solo deben utilizarse si existen valores observados válidos. Si se usan, debes documentar claramente que predicen decisiones observadas del operador y no necesariamente el ajuste físicamente óptimo.

No promociones automáticamente un modelo solo porque el entrenamiento terminó.

VALIDACIÓN

Implementa o utiliza pruebas para verificar:

- aiMode 0 no entrena ni infiere;
- aiMode 1 captura audio y contexto sin bloquear;
- aiMode 2 infiere en segundo plano;
- audio y contexto se alinean correctamente;
- las ventanas tienen exactamente cinco segundos;
- las sesiones no mezclan datos;
- las respuestas mantienen la correlación;
- el entrenamiento no utiliza predicciones como labels;
- los targets no producen fuga de información;
- el modelo no responde con overrides si el checkpoint no contiene esas cabezas;
- una sesión lenta de inferencia no detiene la recepción;
- la reconexión y el stop no corrompen la sesión.

Calcula como mínimo:

- accuracy;
- precision, recall y F1 por clase;
- matriz de confusión;
- soporte por clase;
- calibración de confianza;
- errores por máquina;
- errores por operación;
- latencia de inferencia;
- cola pendiente;
- ventanas perdidas;
- ventanas descartadas por mala alineación.

MODO DE DESPLIEGUE

Implementa primero un modo shadow:

- El modelo recibe los datos reales.
- Genera predicciones.
- Guarda las respuestas.
- No ejecuta comandos automáticos sobre la CNC.
- Las predicciones se comparan posteriormente con la clasificación del operador.

Hasta que las métricas sean aceptables y exista validación real, las salidas deben marcarse como experimentales o diagnostic_only.

No permitas que spindleOverridePercent o feedOverridePercent provoquen directamente una modificación automática en la máquina sin una capa explícita de autorización, límites y aprobación.

FORMA DE TRABAJO

Antes de modificar código:

1. Inspecciona todo el flujo actual desde machining_monitor_socket.py.
2. Revisa SocketTrainingBridge, TrainingCoordinator, InferenceCoordinator, StreamingClassifier, fourclass_data.py y el contrato del productor C#.
3. Identifica qué ya funciona y qué falta.
4. Comprueba el formato real de los payloads.
5. Revisa los datasets y checkpoints existentes.
6. No inventes datos, labels, campos ni métricas.

Después:

1. Presenta un diagnóstico breve.
2. Presenta los cambios necesarios por archivo.
3. Implementa los cambios.
4. Ejecuta las pruebas unitarias y de integración.
5. Ejecuta una prueba local aislada con audio y contexto de ejemplo.
6. Verifica que aiMode 0, 1 y 2 tienen comportamientos diferentes.
7. Entrega los comandos exactos para entrenar y ejecutar el sistema.
8. Indica claramente qué está probado y qué todavía requiere una prueba con una CNC real.

CRITERIO DE FINALIZACIÓN

No declares el trabajo terminado solo porque el servidor arranque o porque el checkpoint cargue.

El trabajo solo se considera terminado cuando:

- aiMode 0, 1 y 2 cumplen el contrato;
- el audio y contexto se reciben y alinean;
- el entrenamiento usa datos reales del operador;
- la inferencia usa audio + contexto;
- las salidas de calidad y ajustes están correlacionadas;
- el sistema no bloquea la recepción;
- existen pruebas automatizadas;
- existe un modo shadow seguro;
- los resultados y limitaciones están documentados;
- no se presenta un modelo sintético como modelo productivo.