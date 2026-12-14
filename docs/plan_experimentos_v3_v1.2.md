# Plan de experimentos v3

**Proyecto:** clasificación de la severidad de la RD con una red liviana frente a una red grande (artículo v3.6, SIMBig 2026)
**Para:** Claude Code en el PC (`C:\RD_Screening\`)
**Versión del plan:** 1.2 (13/12/2026). Cambio frente a 1.1: la capa final de 5 salidas se reinicializa con la inicialización por defecto de PyTorch (`nn.Linear.reset_parameters`), la misma en las tres redes (sección 4 y anexo). Cambio de 1.1 frente a 1.0: el control con etiquetas permutadas se entrena un número fijo de épocas, con la secuencia de tasas del modelo original, y se guarda la última época (notebook 07, paso 3)
**Regla general:** este documento fija el diseño. Si algo no se puede cumplir tal como está escrito, se detiene y se pregunta; no se ajusta en silencio.

---

## 0. Resumen del diseño

| Elemento | Valor fijo |
|---|---|
| Pregunta | ¿Una red pequeña clasifica la severidad de la RD y señala las lesiones tan bien como una red grande, y con qué fracción de su costo? |
| Red liviana | MobileNetV4-Conv-Small, `timm`: `mobilenetv4_conv_small.e2400_r224_in1k` |
| Red grande | InceptionNeXt-Tiny, `timm`: `inception_next_tiny.sail_in1k` |
| Referencia | ResNet-50, `timm`: `resnet50.a1_in1k` (**confirmar**; alternativa `resnet50.tv_in1k`) |
| Datos de desempeño | APTOS 2019 ya preprocesado: 3471 imágenes, 512 × 512, 5 particiones de la v2 |
| Datos de explicación | TJDR ya preprocesado: 349 imágenes, 310 con lesiones |
| Semillas | 42, 43 y 44 |
| Corridas | 3 redes × 5 particiones × 3 semillas = **45**, más 3 modelos con etiquetas permutadas |
| Decodificación | Clase más probable (argmax) y ordinal (grado esperado con umbrales) |
| Explicación | Grad-CAM, Grad-CAM++ (mapas de activación) y SmoothGrad (gradientes) |
| Fuera del diseño | Dilatación, promedio sobre volteos, SHAP, Occlusion, ConvNeXt-Tiny, MobileNetV3 |

Objetivos específicos del artículo y qué notebook los cubre:

| Objetivo | Notebook |
|---|---|
| OE1: desempeño y derivación | 08, 12 |
| OE2: costo | 09 |
| OE3: explicación (fiabilidad, Dice, exhaustividad, AOPC) | 10, 11, 12 |
| OE4: efecto de la decodificación ordinal | 08, 10, 12 |

---

## 1. Reglas para la implementación

1. **No tocar nada de la v2.** Todo lo nuevo va en `C:\RD_Screening\resultados_v3\` y `C:\RD_Screening\modelos_v3\`. Los datos preprocesados y las particiones se leen, no se regeneran.
2. **Hiperparámetros fijos e iguales para las tres redes** (sección 4). No se ajustan por red.
3. **Registro previo.** Antes de la primera corrida de entrenamiento se crea `resultados_v3\plan_v3.json` (sección 3) y se guarda su hash SHA-256 en `plan_v3.sha256`. Todos los notebooks lo leen y verifican el hash al iniciar. Si el hash no coincide, se detienen.
4. **Cada corrida guarda** `config.json`, `entorno.json` (Python, PyTorch, torchvision, timm, CUDA, cuDNN, GPU, driver), `historial.csv`, `predicciones_validacion.csv`, `predicciones_prueba.csv` y `metricas.json`, como en la v2.
5. **Guardado atómico** de modelos y puntos de control (archivo temporal y luego `os.replace`), y reanudación completa (pesos, optimizador, scheduler, GradScaler, contador de parada, estado del azar).
6. **Código común en `codigo\rd_comun_v3.py`** (copia de `rd_comun.py` extendida). No editar `rd_comun.py`, para que la v2 siga siendo reproducible.
7. **Formato de los resultados:** 4 decimales para QWK, Dice, exhaustividad, AOPC, Spearman y valores p; 2 para GMACs, ms y segundos; porcentajes con 1 decimal; punto decimal.

---

## 2. Estructura de carpetas

```
C:\RD_Screening\
├── codigo\
│   ├── rd_comun.py              # v2, no se edita
│   └── rd_comun_v3.py           # nuevo
├── modelos_v3\{red}\semilla{s}\fold{i}.pt
├── checkpoints_v3\{red}_s{s}_f{i}\ultimo.pt      # se borra al terminar cada corrida
└── resultados_v3\
    ├── plan_v3.json
    ├── plan_v3.sha256
    ├── 06_verificacion\
    ├── 07_entrenamiento\{red}\semilla{s}\fold{i}\
    ├── 07_entrenamiento\etiquetas_permutadas\{red}\
    ├── 08_desempeno\
    ├── 09_costo\
    ├── 10_explicaciones\{red}\{metodo}\{decodificacion}\
    ├── 11_fiabilidad\
    └── 12_analisis\
```

Nombres de red en el código: `mobilenetv4_small`, `inceptionnext_tiny`, `resnet50`.

---

## 3. Contenido de `plan_v3.json`

```json
{
  "fecha_registro": "AAAA-MM-DD",
  "redes": {
    "mobilenetv4_small": "mobilenetv4_conv_small.e2400_r224_in1k",
    "inceptionnext_tiny": "inception_next_tiny.sail_in1k",
    "resnet50": "resnet50.a1_in1k"
  },
  "semillas": [42, 43, 44],
  "particiones": "las de la v2 (StratifiedGroupKFold, semilla 42)",
  "tamano": 512,
  "grado_referible": 2,
  "margenes_no_inferioridad": {"qwk": 0.025, "sensibilidad_referible_pp": 5.0},
  "bootstrap": {"remuestreos": 2000, "semilla": 42, "intervalo": "percentil 95%"},
  "explicacion": {
    "metodos": ["gradcam", "gradcampp", "smoothgrad"],
    "smoothgrad": {"copias": 25, "sigma_fraccion_rango": 0.15, "mapa": "abs del gradiente promedio, suma de canales"},
    "region_top": 0.10,
    "aopc": {"pasos": 50, "fraccion_por_paso": 0.02, "relleno": "negro antes de normalizar"},
    "aopc_modelos": "los 15 por red; si el tiempo estimado en 06 supera el límite, solo semilla 42 (decidir ANTES de entrenar)"
  },
  "fiabilidad": {"lado_spearman": 64, "umbral_mediana": 0.5, "modelo": "fold 1, semilla 42"},
  "pruebas_explicacion": "Wilcoxon pareada bilateral por imagen, corrección de Holm por métrica"
}
```

La línea `aopc_modelos` se resuelve con el resultado del notebook 06 y se escribe antes de entrenar.

---

## 4. Protocolo de entrenamiento (igual a la v2, salvo los pesos)

| Elemento | Valor |
|---|---|
| Construcción | `timm.create_model(nombre, pretrained=True, num_classes=5)`; sin capas nuevas; `drop_rate` y `drop_path_rate` por defecto de `timm`, registrados en `config.json`. **La capa final de 5 salidas se reinicializa con `nn.Linear.reset_parameters()` (por defecto de PyTorch), igual en las tres redes** (plan 1.2) |
| Normalización | La de cada modelo, leída de `model.pretrained_cfg` (`mean`, `std`); registrada en `config.json` |
| Optimizador | Adam, tasa 1e-4, weight decay 1e-5 |
| Ajuste de la tasa | ReduceLROnPlateau sobre QWK de validación, factor 0.5, se reduce tras 3 épocas sin mejora (`patience=2` en PyTorch) |
| Parada temprana | 5 épocas sin mejora del QWK de validación; máximo 50 |
| Lote | 16 × 2 pasos de acumulación = 32 efectivo (si una red no entra: 8 × 4, decidido en 06) |
| Pérdida | Entropía cruzada con pesos de clase `w_c = N/(K n_c)` de cada partición (`pesos_clase.csv` de la v2) |
| Aumento | Volteo horizontal y vertical (p = 0.5), rotación 0° a 360° con relleno negro |
| Precisión | Mixta float16 |
| Modelo guardado | El de mayor QWK de validación |
| Qué cambia con la semilla | Inicialización de la capa final, orden de los lotes y aumento de datos. Las particiones NO cambian |

---

## 5. Notebooks

### 06 · Verificación de las redes (sin entrenar)

**Objetivo:** confirmar que todo funciona y estimar tiempos antes de gastar horas de GPU.

Pasos:
1. Instalar y fijar la versión de `timm`; registrarla en `entorno.json`.
2. Cargar las tres redes con los nombres exactos de `plan_v3.json`. **Si una etiqueta no existe, detenerse**; no usar otros pesos.
3. Contar parámetros (con la capa de 5 salidas) y GMACs a 224 y a 512 con `torch.utils.flop_counter.FlopCounterMode` (MACs = FLOPs / 2). Comparar los de 224 con los publicados: MobileNetV4-Conv-Small 3.8 M y 0.2 GMACs; InceptionNeXt-Tiny 28.1 M y 4.2 GMACs; ResNet-50 25.6 M y 4.1 GMACs (con 1000 clases). Diferencia aceptable: menos del 5 %.
4. Capa para Grad-CAM y Grad-CAM++: la salida de la última etapa convolucional, **antes** del pooling global.
   - ResNet-50: `layer4`
   - InceptionNeXt-Tiny: `stages[3]` (o `stages[-1]`)
   - MobileNetV4-Conv-Small: el último bloque de `blocks`. **No usar `conv_head`**: en MobileNetV4 de `timm` se aplica después del pooling.
   - Comprobar que las tres dan un mapa de 16 × 16 con entrada de 512 y que el gradiente llega a esa capa.
5. Prueba de memoria: 6 pasos de entrenamiento con lote de 16 a 512, precisión mixta. Registrar memoria máxima y segundos por lote. Si una red no entra, pasar a 8 × 4 para las tres y registrarlo.
6. Estimar horas: (segundos por lote × lotes por época × épocas medias) por corrida, × 15 corridas por red. Usar como épocas medias las de la v2 (`metricas.json` de la v2) como referencia.
7. Estimar el tiempo de explicación: un mapa de cada método y una curva AOPC por red, cronometrados.
8. Con 6 y 7, decidir `aopc_modelos` y escribir `plan_v3.json` y su hash.

**Salida:** `06_verificacion\verificacion.json` con parámetros, GMACs, capas, forma del mapa, memoria, lote elegido, horas estimadas de entrenamiento y de explicación.

**Terminado cuando:** las tres redes cargan, los conteos coinciden con los publicados, las tres capas dan 16 × 16 y existe `plan_v3.json` con su hash.

---

### 07 · Entrenamiento

**Objetivo:** entrenar 45 modelos y 3 modelos con etiquetas permutadas.

Orden:
1. **Piloto:** partición 1, semilla 42, las tres redes. Revisar que el QWK de prueba esté en un rango razonable (en la v2 rondó 0.88 a 0.90) y que las curvas no muestren errores. Si alguna red queda muy por debajo, detenerse y revisar la normalización y la capa final antes de seguir.
2. **Resto:** ciclo automático sobre red × semilla × partición. Cada corrida que ya tenga `metricas.json` se salta; la que tenga punto de control se reanuda.
3. **Etiquetas permutadas (control de fiabilidad), igual que la corrección de la v2:**
   - Un modelo por red, partición 1, semilla 42.
   - Se permutan **todas** las etiquetas de entrenamiento al azar (semilla 42). Las de validación y prueba no se tocan; solo se usan para registrar métricas.
   - **Sin selección por validación ni parada temprana:** se entrena exactamente el mismo número de épocas que entrenó el modelo original de esa red (partición 1, semilla 42; `epocas_entrenadas` de su `metricas.json`) y se guarda **la última época**.
   - **Tasa de aprendizaje:** se reproduce época por época la secuencia de `tasa_aprendizaje` del `historial.csv` del modelo original, en lugar de usar ReduceLROnPlateau, que dependería del QWK sobre etiquetas sin sentido. Así el control difiere del original solo en las etiquetas.
   - Todo lo demás (pesos iniciales, aumento, lote, pérdida con pesos de clase, precisión mixta) igual al original.
   - **Criterio de validez:** QWK de prueba del control ≤ 0.2 (en la v2: 0.005 y −0.106). Si no se cumple, detenerse y consultar.

**Salidas por corrida:** las de la regla 4 de la sección 1, con las probabilidades de las 5 clases por imagen.

**Terminado cuando:** existen las 45 carpetas con `metricas.json` y los 3 modelos permutados, y `resumen_corridas.csv` tiene 48 filas.

---

### 08 · Desempeño y decodificación ordinal

**Objetivo:** OE1 y la parte de desempeño de OE4.

Pasos:
1. Para cada red y semilla, unir las predicciones de prueba de las 5 particiones (3471 imágenes; comprobar que cada imagen aparece una sola vez).
2. **Argmax:** QWK global, proporción de errores de 2 o más grados, exactitud, F1 macro, sensibilidad por grado, sensibilidad y especificidad para RD referible (grado ≥ 2), matriz de confusión.
3. **Ordinal:** grado esperado `ĝ = Σ k·p_k`; cuatro umbrales ajustados para maximizar el QWK **de validación** de cada partición y semilla (mismo algoritmo y punto de partida que la v2: 0.5, 1.5, 2.5, 3.5); aplicarlos a la prueba de esa partición. Mismas métricas que en el paso 2. Guardar los umbrales.
4. Por red: media y desviación entre las 3 semillas del QWK global, y media y desviación entre las 15 particiones-semilla.

**Salidas:** `08_desempeno\metricas_por_red.csv`, `umbrales_ordinales.csv`, predicciones unidas por red y semilla (argmax y ordinal) para el notebook 12, figuras de matrices de confusión.

---

### 09 · Costo computacional

**Objetivo:** OE2.

Medir, para cada red con la capa de 5 salidas y entrada de 512 × 512:
1. Parámetros y GMACs (del notebook 06).
2. **Latencia en GPU:** lote 1, precisión mixta, 20 pasadas de calentamiento y 200 medidas con `torch.cuda.synchronize()`; reportar la mediana en ms (mismo método que la v2).
3. **Rendimiento en GPU:** imágenes por segundo con lote 16. En la v2, MobileNetV3 no fue más rápida que ResNet-50 con lote 1; este dato muestra si la diferencia aparece con lotes.
4. **Latencia en CPU** (recomendado, porque el artículo habla de equipos sin GPU): lote 1, float32, 4 hilos (`torch.set_num_threads(4)`), 5 de calentamiento y 50 medidas; mediana en ms. Registrar el modelo de CPU.
5. Memoria máxima de GPU en inferencia.
6. Segundos por mapa de cada método (se miden en el notebook 10 y se copian aquí).
7. Costo extra de la decodificación ordinal por imagen.

**Salida:** `09_costo\costo.csv` (una fila por red) y `costo.json`.

---

### 10 · Explicaciones

**Objetivo:** OE3 y la parte de explicación de OE4.

Para cada red, cada uno de sus 15 modelos, cada imagen de TJDR (349) y cada decodificación:
1. **Salida que se explica:** con argmax, el logit de la clase predicha; con ordinal, el grado esperado `ĝ` (como en la v2).
2. **Grad-CAM y Grad-CAM++** sobre la capa del notebook 06, en una misma pasada hacia atrás. ReLU, ampliación bilineal a 512 × 512.
3. **SmoothGrad:** 25 copias con ruido gaussiano de σ = 0.15 × (máximo − mínimo de la imagen normalizada); gradiente de la salida respecto de la imagen; promedio de las 25; valor absoluto; suma de canales. Procesar las copias en lotes que entren en memoria.
4. **Métricas por mapa**, idénticas a la v2:
   - Región A = 10 % de píxeles de mayor valor; B = máscara de lesiones.
   - Dice = 2|A∩B| / (|A| + |B|); exhaustividad = |A∩B| / |B|. Solo sobre las 310 imágenes con lesiones.
   - AOPC: tapar en negro el 2, 4, …, 100 % de los píxeles de mayor valor (K = 50) y promediar la caída de la salida explicada. Pasar las 50 imágenes tapadas en lotes. Usar los modelos que indique `aopc_modelos`.
5. **Métrica por imagen** = promedio de los modelos usados (15, o 5 si AOPC queda solo con la semilla 42).
6. Cronometrar los segundos por mapa de cada método y red (para el notebook 09).
7. Guardar los mapas de la partición 1, semilla 42 (reducidos a 128 × 128, float16) para las figuras.
8. Recalcular las referencias: Dice y exhaustividad de un 10 % al azar, y el techo de Dice por imagen.

**Salidas:** `10_explicaciones\{red}\{metodo}\{decodificacion}\metricas_por_imagen.csv` (id, Dice, exhaustividad, AOPC, n de modelos), `tiempos.csv`, `referencias.json`, figuras de ejemplo.

---

### 11 · Fiabilidad de los métodos

**Objetivo:** decidir qué métodos entran en la comparación (pruebas de Adebayo et al., 2018).

Con el modelo de la partición 1, semilla 42, de cada red, sobre las 349 imágenes de TJDR y con la decodificación argmax:
1. **Pesos aleatorios:** reinicializar todos los pesos de la red (misma arquitectura, semilla 42) y generar los mapas.
2. **Etiquetas permutadas:** usar el modelo de control del notebook 07 (última época, entrenamiento de épocas fijas).
3. Reducir cada mapa a 64 × 64 por promedio y calcular la correlación de Spearman con el mapa del modelo entrenado. Reportar la mediana, sobre toda la imagen y solo dentro de la retina.
4. **Regla:** un método es fiable para una red si la mediana es menor que 0.5 en las dos pruebas. Si el mapa aleatorizado es constante (Spearman indefinida), registrar cuántas imágenes y contar esa imagen como correlación 0, como en la v2.

**Salida:** `11_fiabilidad\fiabilidad.csv` (red, método, prueba, mediana total, mediana en retina, imágenes constantes, fiable sí/no) y figura de ejemplos.

---

### 12 · Análisis estadístico, tablas y figuras

**Objetivo:** las cifras del artículo.

1. **Bootstrap pareado** (2000 remuestreos de las 3471 imágenes de prueba, semilla 42). En cada remuestreo, para cada semilla, calcular la métrica de las dos redes sobre las mismas imágenes; la diferencia del remuestreo es el **promedio de las diferencias de las 3 semillas**. Intervalo: percentiles 2.5 y 97.5.
   - Métricas: QWK global y sensibilidad para RD referible (también especificidad y errores de 2 o más grados, como secundarias).
   - Comparaciones: MobileNetV4 frente a InceptionNeXt (principal); MobileNetV4 frente a ResNet-50; InceptionNeXt frente a ResNet-50; ordinal frente a argmax en cada red.
2. **No inferioridad** de MobileNetV4 frente a InceptionNeXt: se declara si el límite inferior del intervalo de (MobileNetV4 − InceptionNeXt) es mayor que −0.025 en QWK y mayor que −5 puntos en sensibilidad referible. Reportar también el caso "no concluyente" si el intervalo cruza el margen.
3. **Explicaciones:** solo métodos fiables según el notebook 11. Wilcoxon pareada **bilateral** por imagen (310) entre redes, para Dice, exhaustividad y AOPC, con corrección de Holm dentro de cada métrica. Reportar mediana de la diferencia y tamaño del efecto (r de rangos).
4. **Tablas en LaTeX** (coma decimal para el artículo): desempeño, costo, fiabilidad, Dice, exhaustividad, AOPC.
5. **Figuras:** matrices de confusión global, QWK frente a GMACs (las tres redes, con barras de error entre semillas), ejemplos de mapas con lesiones superpuestas, gráfico de fiabilidad.
6. **Completar `datos_articulo_v3.md`** con todas las cifras, siguiendo el formato de `datos_articulo_completo.md` de la v2, para escribir los resultados del artículo.

---

## 6. Calendario sugerido

| Paso | Contenido | Condición para avanzar |
|---|---|---|
| 1 | Notebook 06 y `plan_v3.json` | Todo verificado y hash guardado |
| 2 | Piloto del 07 (3 corridas) | QWK razonable en las tres redes |
| 3 | Resto del 07 (42 + 3 permutadas) | 48 filas en el resumen |
| 4 | 08 y 09 | Mientras corre el 10, si la GPU lo permite el 09 va al final |
| 5 | 11 antes que 10 | Así el 10 puede omitir el AOPC de métodos no fiables si falta tiempo |
| 6 | 10 | Métricas por imagen completas |
| 7 | 12 y `datos_articulo_v3.md` | Datos listos para el artículo |

Las duraciones salen del notebook 06. Si el total no cabe en el tiempo disponible, la única reducción permitida, y decidida antes de entrenar, es pasar AOPC a la semilla 42. No se reduce el número de semillas después de ver resultados.

---

## 7. Riesgos y qué hacer

| Riesgo | Acción |
|---|---|
| Una etiqueta de pesos no existe en la versión de `timm` | Detenerse y consultar; no sustituir |
| InceptionNeXt no entra con lote 16 | 8 × 4 para las tres redes, registrado en `plan_v3.json` |
| MobileNetV4 rinde muy por debajo en el piloto | Revisar normalización (`pretrained_cfg`) y la capa final antes de seguir |
| El gradiente no llega a la capa elegida de Grad-CAM | Elegir la capa anterior con mapa espacial y registrarlo |
| Un método no pasa la fiabilidad | Se reporta como no fiable y no entra en la comparación; no se cambia el método |
| No inferioridad no concluyente | Se reporta el intervalo tal cual |
| Tiempo insuficiente | Solo la reducción de la sección 6 |

---

## 8. Qué cambió frente a la v2

- Redes: MobileNetV4-Conv-Small, InceptionNeXt-Tiny y ResNet-50, todas desde `timm` (antes ResNet-50 y MobileNetV3 de `torchvision`).
- Tres semillas por partición (antes una).
- Explicación: Grad-CAM, Grad-CAM++ y SmoothGrad (antes Grad-CAM, SHAP y Occlusion).
- Sin dilatación ni promedio sobre volteos; la decodificación ordinal se mantiene.
- Pruebas de Wilcoxon bilaterales, porque el artículo ya no plantea hipótesis direccionales.
- Latencia en CPU y rendimiento con lote 16, como mediciones nuevas de costo.

---

## Anexo · Cambio 1.2: inicialización de la capa final (13/12/2026)

**Qué se observó en el piloto (plan 1.1, partición 1, semilla 42).** MobileNetV4-Conv-Small quedó con QWK de prueba 0.8376 (validación 0.9092), frente a 0.9133 de InceptionNeXt-Tiny y 0.9108 de ResNet-50. La normalización era correcta (la misma `mean`/`std` de ImageNet en las tres).

**Causa.** `timm` inicializa la capa final con una regla distinta por familia. En MobileNetV4 usa la de EfficientNet, U(±1/√(fan_in + fan_out)) con fan_in = 0, es decir U(±1/√5) = ±0.447: pesos con desviación 0.258, frente a 0.020 (InceptionNeXt) y 0.013 (ResNet-50). Con imágenes reales, los logits iniciales de MobileNetV4 tenían |logit| medio 3.02 y entropía cruzada inicial 5.47; en las otras dos redes, 0.04 a 0.23 y 1.63 (≈ ln 5). La capa final al azar domina los primeros gradientes y degrada los rasgos preentrenados: pérdida de entrenamiento de la época 1 de 2.86 (frente a 1.08 y 1.22) y final de 0.52 (frente a 0.19).

**Cambio.** La capa final de 5 salidas de las tres redes se reinicializa con `nn.Linear.reset_parameters()` (U(±1/√fan_in) para pesos y sesgo), controlada por la semilla. En ResNet-50 no cambia nada (timm ya la usaba); en InceptionNeXt cambia poco (desviación 0.020 a 0.013); en MobileNetV4 corrige la escala. No es un ajuste por red: la regla es la misma para las tres.

**Consecuencias.** Se archivan el plan 1.1 registrado y las 3 corridas del piloto en `resultados_v3\_descartado_piloto_plan_1.1\` (no se borran), se vuelve a ejecutar el notebook 06 para registrar el plan 1.2 y se repite el piloto de las tres redes. Todavía no se había empezado el ciclo completo.

**Alcance de la reinicialización.** Solo la última capa lineal (la que da las 5 salidas, `get_classifier()` de timm): `fc` en ResNet-50, `classifier` en MobileNetV4 y `head.fc2` en InceptionNeXt-Tiny. En InceptionNeXt la cabeza tiene dos capas (`fc1`, normalización y `fc2`): `fc1` y la normalización conservan los pesos preentrenados. Verificado tensor por tensor contra el modelo preentrenado de 1000 clases: en las tres redes solo cambian el peso y el sesgo de esa última capa.

**Regla tras el cambio.** Si con esta corrección MobileNetV4 sigue por debajo en el piloto, es un resultado real y se reporta tal cual. No se ajusta nada más solo para esa red.
