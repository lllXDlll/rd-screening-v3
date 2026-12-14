# Red liviana frente a red grande para graduar la retinopatía diabética (v3)

Código para reproducir desde cero el experimento v3: clasificación de la severidad de la retinopatía diabética (5 grados) con una red liviana (MobileNetV4-Conv-Small) frente a dos grandes (InceptionNeXt-Tiny y ResNet-50). Incluye la evaluación de los mapas de explicación (Grad-CAM, Grad-CAM++ y SmoothGrad) contra las lesiones anotadas de TJDR.

El protocolo está pre-registrado. `resultados_v3/plan_v3.json` es el plan registrado (versión 1.2) y `plan_v3.sha256` es su hash. Todos los notebooks lo verifican al empezar y se detienen si el archivo cambió. La historia del plan está en `docs/`.

## Requisitos

- **Python 3.15.2.** Instala los paquetes con `pip install -r requirements.txt`; las versiones son las de la ejecución original.
- **GPU NVIDIA con CUDA 13.0.** El original usó una RTX 4070 SUPER de 12 GB, con el driver 621.01. Los notebooks 01, 02, 08, 12 y 13 no necesitan GPU.
- **Una cuenta de Kaggle** con `kaggle.json`, puesto en la raíz del repositorio o en `~/.kaggle/`. Hay que aceptar las reglas de la competición [APTOS 2019](https://www.kaggle.com/competitions/aptos2019-blindness-detection/rules). `kaggle.json` está en `.gitignore`: **no lo subas**.
- **Unos 20 GB libres** durante la descarga de APTOS. Los 45 modelos entrenados ocupan unos 3 GB.
- **Git LFS**, solo si quieres clonar los modelos publicados de `modelos/` (`git lfs install` antes de clonar).

## De dónde salen los datos

Las imágenes **no están en el repositorio**: cada conjunto tiene su propia licencia y hay que obtenerlo de su fuente. Los notebooks 01 y 02 las descargan solos con la API de Kaggle. Lo único que tienes que hacer es crear la credencial y aceptar las condiciones.

| Conjunto | Para qué se usa | Fuente | Qué se descarga | Condiciones |
|---|---|---|---|---|
| **APTOS 2019 Blindness Detection** | Entrenar y evaluar la clasificación (5 grados) | Competición de Kaggle `aptos2019-blindness-detection`: https://www.kaggle.com/competitions/aptos2019-blindness-detection | `train.csv` y `train_images/`: 3662 fotos con su grado. Las imágenes de test de la competición no se usan, porque no tienen etiqueta | Las reglas de la competición. Hay que aceptarlas en la página *Rules* con tu cuenta, o la descarga falla con error 403 |
| **TJDR** | Evaluar los mapas de explicación contra las lesiones anotadas píxel a píxel. No se entrena con él | Copia publicada en Kaggle `romilagarwal2004/tjdr-dataset`: https://www.kaggle.com/datasets/romilagarwal2004/tjdr-dataset | Las fotos con su máscara de lesiones: 349 pares (236 de train y 113 de test) | La licencia indicada en la página del dataset. Cita el artículo original de TJDR, que la página enlaza |

**Pasos:**
1. Crea una cuenta en https://www.kaggle.com.
2. En *Settings → API → Create New Token*, descarga `kaggle.json` y ponlo en la raíz del repositorio o en `~/.kaggle/`.
3. Acepta las reglas de la competición APTOS 2019.
4. Ejecuta 01 y 02.

**Sin la API (descarga manual):**
- APTOS: descarga el zip desde la pestaña *Data* de la competición y deja `train.csv` y `train_images/` en `crudo/aptos/`.
- TJDR: deja el zip descargado como `crudo/tjdr-dataset.zip`.

En ambos casos, los notebooks se saltan la descarga si encuentran los archivos.

**Comprobación:** el preprocesamiento es determinista. Por eso 01 y 02 comparan solos sus cifras, las particiones y el registro de TJDR con los de la ejecución original, guardados en `referencia/`. Si los archivos de Kaggle cambiaron o las versiones de las librerías son otras, verás un aviso.

## Orden de ejecución

Ejecuta los notebooks desde la carpeta `notebooks/`, con Jupyter o con `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 <notebook>`. Todas las rutas son relativas a la raíz del repositorio. Para usar otra carpeta, define la variable de entorno `RD_RAIZ`.

| # | Notebook | Qué hace | GPU | Duración original |
|---|---|---|---|---|
| 01 | `01_preprocesamiento_aptos_pc` | Descarga APTOS 2019, recorta y redimensiona a 512 × 512, elimina duplicados, crea las 5 particiones (semilla 42) y los pesos de clase. Escribe en `datos/` | no | — |
| 02 | `02_preprocesamiento_tjdr_pc` | Descarga TJDR y preprocesa la foto y la máscara de lesiones con las mismas coordenadas | no | — |
| 06 | `06_verificacion_redes` | Verifica las redes (timm), las capas de Grad-CAM, la memoria y los tiempos. Como el plan ya está registrado, solo comprueba su hash | sí | minutos |
| 07 | `07_entrenamiento` | Entrena en tres fases que se cambian con `FASE` en la configuración: `piloto` → `completo` → `permutadas` | sí | ~3.5 h |
| 08 | `08_desempeno` | Métricas de clasificación: argmax y decodificación ordinal | no | segundos |
| 11 | `11_fiabilidad` | Pruebas de aleatorización: pesos aleatorios y etiquetas permutadas | sí | ~15 min |
| 10 | `10_explicaciones` | Mapas de explicación, Dice, exhaustividad y AOPC de los 15 modelos por red. Se puede reanudar | sí | ~5 h |
| 09 | `09_costo` | Latencia, rendimiento y memoria. Deja la GPU libre mientras corre | sí | ~1 min |
| 12 | `12_analisis` | Bootstrap, no inferioridad, Wilcoxon con Holm, tablas LaTeX y `datos_articulo_v3.md` | no | segundos |
| 13 | `13_figuras_articulo` | Figuras para IEEE a dos columnas (PDF vectorial y PNG a 600 dpi) | no | ~1 min |

El orden 08 → 11 → 10 → 09 → 12 es el de la ejecución original. 09 lee los tiempos de 10, y 12 necesita todo lo anterior.

**Entrenamiento (07).** Primero `FASE = "piloto"`: partición 1, semilla 42, y revisión de las curvas. Después `FASE = "completo"` con `PILOTO_REVISADO = True`: 3 redes × 3 semillas (42, 43 y 44) × 5 particiones. Por último, `FASE = "permutadas"`: un control por red con las etiquetas de entrenamiento permutadas. El control es válido si su QWK de prueba es ≤ 0.2. Los puntos de control permiten reanudar una corrida interrumpida.

## Cómo comprobar la reproducción

`referencia/` tiene los resultados de la ejecución original (13/12/2026) para compararlos con los tuyos:

- `referencia/01_preprocesamiento/`, `referencia/02_preprocesamiento_tjdr/`, `referencia/particiones/` y `referencia/tjdr_registro.csv` deben coincidir con lo que generan 01 y 02 en `datos/`. Si no coinciden, el resto no será comparable.
- `referencia/07_entrenamiento/resumen_corridas.csv` contiene las 45 corridas y los 3 controles.
- `referencia/08_desempeno/` a `referencia/13_figuras/` contienen las métricas, los costos, la fiabilidad, los análisis, las tablas LaTeX y algunas figuras.
- `referencia/datos_articulo_v3.md` resume todas las cifras del artículo.

El entrenamiento en GPU no es determinista bit a bit (cuDNN, AMP float16), así que las cifras pueden variar ligeramente. Los tiempos y la latencia de 06 y 09 dependen del hardware.

## Estructura

```
codigo/rd_comun_v3.py     funciones comunes (modelos, métricas, explicaciones, estadística)
notebooks/                01–02 (datos) y 06–13 (experimento)
resultados_v3/            plan registrado; aquí escriben los notebooks (ignorado por git, salvo el plan)
docs/                     plan v1.0, v1.1 y v1.2, y la nota del piloto descartado con el plan 1.1
referencia/               resultados de la ejecución original, para comparar (01 y 02 los usan solos)
modelos/                  un modelo entrenado por red (partición 1, semilla 42), en Git LFS; ver modelos/LEEME.md
```

Carpetas que se crean al ejecutar y que git ignora: `crudo/`, `trabajo/`, `datos/`, `resultados/`, `modelos_v3/` y `checkpoints_v3/`.

## Modelos publicados

`modelos/` tiene un modelo entrenado por red: el de la partición 1 con la semilla 42. Son los mismos de las pruebas de fiabilidad y de las figuras de mapas. Los umbrales ordinales, el SHA-256 y un ejemplo de uso están en `modelos/LEEME.md`. Para el experimento completo hay que entrenar los 45 modelos con el notebook 07.

## Cambios respecto de los notebooks originales

Se hicieron solo para que funcionen fuera del equipo original:

- Las rutas fijas `C:\RD_Screening` se reemplazaron por `RAIZ` (la carpeta padre de `notebooks/`, o `RD_RAIZ`).
- En 06, la estimación de horas leía las épocas de los entrenamientos de la v2. Si no están, ahora usa el valor registrado (`EPOCAS_MEDIAS_V2_REGISTRADAS`). Solo afecta la estimación, no el plan.
- Se borraron las salidas de los notebooks.
- 01 y 02 ya no dependen de archivos de una ejecución anterior. Las decisiones del protocolo (umbral de Hamming 0 y los 3 pares de duplicados confirmados a mano) están escritas en el código. Las comprobaciones comparan con la ejecución original en `referencia/`, incluidas las particiones y el registro de TJDR. En `referencia/01_preprocesamiento/resumen_01.json` solo se cambió el texto de `nota_revision_umbral`, que no se compara.
- En 01, la celda de instalación quedó comentada: los paquetes se instalan con `requirements.txt`.
- En `referencia/09_costo/costo.json` se reemplazó el nombre de usuario de Windows por `<usuario>` en la lista de procesos de la GPU.

La documentación (`docs/`) y el texto de los notebooks todavía mencionan `C:\RD_Screening`, la carpeta original.

## Licencia

El código y los notebooks se publican bajo la licencia MIT (ver `LICENSE`). La licencia no cubre los datos: APTOS 2019 y TJDR no están en el repositorio y se rigen por sus propias condiciones (ver *De dónde salen los datos*). Los modelos de `modelos/` se entrenaron con APTOS 2019, así que quien los use debe respetar también las reglas de esa competición. No están validados para uso clínico.
