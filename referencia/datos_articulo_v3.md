# Datos para el artículo v3

**Completado por:** notebook 12 (`experimentov2.0\notebooks\12_analisis.ipynb`), leyendo `experimentov2.0\resultados_v3\`. **Fecha:** 13/12/2026. **Plan:** 1.2 (registrado el 2026-12-13, SHA-256 `6bfb78fe4516e80a7a58ef8ed27aea8f6e04f302e508a906ae5713f9fa5de1b9`).
**Formato:** 4 decimales para QWK, Dice, exhaustividad, AOPC, Spearman y valores p; 2 para GMACs, ms y segundos; porcentajes con 1 decimal. Separador decimal: punto.

---

## 1. Entorno de ejecución

| Elemento | Valor |
|---|---|
| Sistema operativo | Windows 11 (10.0.26300) |
| GPU | NVIDIA GeForce RTX 4070 SUPER |
| Driver NVIDIA | 621.01 |
| CPU | 12th Gen Intel(R) Core(TM) i5-12400F |
| CUDA / cuDNN | 13.0 / 92400 |
| Python | 3.15.2 |
| PyTorch / torchvision | 2.14.1+cu130 / 0.29.1+cu130 |
| timm | 1.0.32 |

## 2. Redes

| Red | Pesos (timm) | Parámetros (M, 5 salidas) | GMACs 224 (1000 clases) | GMACs 512 (5 salidas) | Capa Grad-CAM |
|---|---|---|---|---|---|
| MobileNetV4-Conv-Small | `mobilenetv4_conv_small.e2400_r224_in1k` | 2.50 | 0.19 | 0.96 | `blocks[-1]` |
| InceptionNeXt-Tiny | `inception_next_tiny.sail_in1k` | 25.76 | 4.19 | 21.86 | `stages[-1]` |
| ResNet-50 | `resnet50.tv_in1k` | 23.52 | 4.09 | 21.35 | `layer4` |

## 3. Entrenamiento

Lote 16 × 2 (efectivo 32); capa final: nn.Linear.reset_parameters() de PyTorch (por defecto), igual en las tres redes.

| Red | Corridas | Épocas entrenadas: media (mín–máx) | Mejor época media | Minutos totales | Corridas que llegaron a 50 | Memoria máx. GPU (GB) |
|---|---|---|---|---|---|---|
| MobileNetV4-Conv-Small | 15 | 16.4 (9–21) | 11.4 | 23.42 | 0 | 1.24 |
| InceptionNeXt-Tiny | 15 | 13.6 (7–31) | 8.6 | 75.65 | 0 | 5.77 |
| ResNet-50 | 15 | 14.1 (7–20) | 9.1 | 72.51 | 0 | 4.65 |

## 4. Clasificación

QWK global = sobre las 3471 imágenes (5 pruebas unidas) de cada semilla; media ± DE entre las 3 semillas. QWK (15) = media ± DE entre particiones-semilla. IC 95 % bootstrap de la media de semillas.

| Red | Decodificación | QWK global | IC 95 % | QWK (15) | Errores ≥ 2 (%) | Sens. referible (%) | Esp. referible (%) | Exactitud (%) | F1 macro |
|---|---|---|---|---|---|---|---|---|---|
| MobileNetV4-Conv-Small | argmax | 0.8734 ± 0.0030 | [0.8628, 0.8839] | 0.8734 ± 0.0143 | 5.3 | 84.9 | 95.6 | 80.1 | 0.6424 |
| MobileNetV4-Conv-Small | ordinal | 0.8924 ± 0.0019 | [0.8844, 0.9003] | 0.8925 ± 0.0166 | 3.5 | 92.9 | 92.4 | 77.5 | 0.6001 |
| InceptionNeXt-Tiny | argmax | 0.9043 ± 0.0056 | [0.8958, 0.9125] | 0.9046 ± 0.0140 | 3.6 | 89.6 | 94.9 | 82.0 | 0.6756 |
| InceptionNeXt-Tiny | ordinal | 0.9134 ± 0.0039 | [0.9057, 0.9206] | 0.9134 ± 0.0119 | 2.7 | 93.9 | 92.6 | 81.4 | 0.6535 |
| ResNet-50 | argmax | 0.8967 ± 0.0050 | [0.8877, 0.9051] | 0.8969 ± 0.0119 | 4.0 | 87.2 | 96.0 | 81.5 | 0.6703 |
| ResNet-50 | ordinal | 0.9107 ± 0.0016 | [0.9032, 0.9178] | 0.9108 ± 0.0061 | 3.0 | 94.3 | 92.7 | 81.4 | 0.6532 |

### 4.1 Sensibilidad por grado (%, media de 3 semillas)

| Red | Decodificación | Sin RD | Leve | Moderada | Severa | Proliferativa |
|---|---|---|---|---|---|---|
| MobileNetV4-Conv-Small | argmax | 98.1 | 67.3 | 63.4 | 49.8 | 52.0 |
| MobileNetV4-Conv-Small | ordinal | 96.8 | 48.7 | 65.2 | 61.3 | 36.8 |
| InceptionNeXt-Tiny | argmax | 98.8 | 64.8 | 66.3 | 59.1 | 59.1 |
| InceptionNeXt-Tiny | ordinal | 98.2 | 50.2 | 73.3 | 54.6 | 52.7 |
| ResNet-50 | argmax | 98.4 | 72.3 | 64.3 | 56.7 | 55.1 |
| ResNet-50 | ordinal | 97.9 | 52.3 | 74.2 | 52.8 | 50.6 |

### 4.2 Umbrales de la decodificación ordinal (media de 15)

| Red | u1 | u2 | u3 | u4 |
|---|---|---|---|---|
| MobileNetV4-Conv-Small | 0.672 | 1.373 | 2.500 | 3.415 |
| InceptionNeXt-Tiny | 0.545 | 1.406 | 2.674 | 3.383 |
| ResNet-50 | 0.557 | 1.355 | 2.705 | 3.358 |

## 5. Comparaciones (bootstrap pareado, 2000 remuestreos, promedio de las diferencias de las 3 semillas)

| Comparación | Decodificación | Métrica | Diferencia | IC 95 % |
|---|---|---|---|---|
| MobileNetV4 − InceptionNeXt **(principal)** | argmax | QWK | -0.0309 | [-0.0380, -0.0236] |
| MobileNetV4 − InceptionNeXt **(principal)** | argmax | Sens. referible (pp) | -4.7 | [-6.0, -3.4] |
| MobileNetV4 − InceptionNeXt **(principal)** | argmax | Esp. referible (pp) | 0.7 | [0.2, 1.2] |
| MobileNetV4 − InceptionNeXt **(principal)** | argmax | Errores ≥ 2 (pp) | 1.7 | [1.3, 2.2] |
| MobileNetV4 − ResNet-50 | argmax | QWK | -0.0233 | [-0.0307, -0.0161] |
| MobileNetV4 − ResNet-50 | argmax | Sens. referible (pp) | -2.4 | [-3.6, -1.1] |
| MobileNetV4 − ResNet-50 | argmax | Esp. referible (pp) | -0.4 | [-1.0, 0.1] |
| MobileNetV4 − ResNet-50 | argmax | Errores ≥ 2 (pp) | 1.3 | [0.9, 1.8] |
| InceptionNeXt − ResNet-50 | argmax | QWK | 0.0076 | [0.0013, 0.0139] |
| InceptionNeXt − ResNet-50 | argmax | Sens. referible (pp) | 2.3 | [1.2, 3.5] |
| InceptionNeXt − ResNet-50 | argmax | Esp. referible (pp) | -1.1 | [-1.6, -0.6] |
| InceptionNeXt − ResNet-50 | argmax | Errores ≥ 2 (pp) | -0.4 | [-0.8, -0.0] |
| MobileNetV4 − InceptionNeXt | ordinal | QWK | -0.0209 | [-0.0265, -0.0155] |
| MobileNetV4 − InceptionNeXt | ordinal | Sens. referible (pp) | -0.9 | [-1.9, 0.0] |
| MobileNetV4 − InceptionNeXt | ordinal | Esp. referible (pp) | -0.2 | [-0.7, 0.3] |
| MobileNetV4 − InceptionNeXt | ordinal | Errores ≥ 2 (pp) | 0.8 | [0.4, 1.2] |
| MobileNetV4 − ResNet-50 | ordinal | QWK | -0.0183 | [-0.0239, -0.0130] |
| MobileNetV4 − ResNet-50 | ordinal | Sens. referible (pp) | -1.4 | [-2.4, -0.5] |
| MobileNetV4 − ResNet-50 | ordinal | Esp. referible (pp) | -0.4 | [-0.9, 0.2] |
| MobileNetV4 − ResNet-50 | ordinal | Errores ≥ 2 (pp) | 0.5 | [0.1, 0.9] |
| InceptionNeXt − ResNet-50 | ordinal | QWK | 0.0026 | [-0.0026, 0.0078] |
| InceptionNeXt − ResNet-50 | ordinal | Sens. referible (pp) | -0.5 | [-1.3, 0.4] |
| InceptionNeXt − ResNet-50 | ordinal | Esp. referible (pp) | -0.2 | [-0.6, 0.3] |
| InceptionNeXt − ResNet-50 | ordinal | Errores ≥ 2 (pp) | -0.3 | [-0.6, 0.1] |
| MobileNetV4: ordinal − argmax | ordinal − argmax | QWK | 0.0190 | [0.0137, 0.0245] |
| MobileNetV4: ordinal − argmax | ordinal − argmax | Sens. referible (pp) | 8.1 | [7.0, 9.1] |
| MobileNetV4: ordinal − argmax | ordinal − argmax | Esp. referible (pp) | -3.2 | [-3.8, -2.7] |
| MobileNetV4: ordinal − argmax | ordinal − argmax | Errores ≥ 2 (pp) | -1.8 | [-2.2, -1.4] |
| InceptionNeXt: ordinal − argmax | ordinal − argmax | QWK | 0.0090 | [0.0053, 0.0127] |
| InceptionNeXt: ordinal − argmax | ordinal − argmax | Sens. referible (pp) | 4.3 | [3.5, 5.1] |
| InceptionNeXt: ordinal − argmax | ordinal − argmax | Esp. referible (pp) | -2.4 | [-2.8, -1.9] |
| InceptionNeXt: ordinal − argmax | ordinal − argmax | Errores ≥ 2 (pp) | -0.9 | [-1.1, -0.6] |
| ResNet-50: ordinal − argmax | ordinal − argmax | QWK | 0.0140 | [0.0100, 0.0181] |
| ResNet-50: ordinal − argmax | ordinal − argmax | Sens. referible (pp) | 7.1 | [6.1, 8.1] |
| ResNet-50: ordinal − argmax | ordinal − argmax | Esp. referible (pp) | -3.3 | [-3.9, -2.7] |
| ResNet-50: ordinal − argmax | ordinal − argmax | Errores ≥ 2 (pp) | -1.0 | [-1.3, -0.7] |

### 5.1 No inferioridad de MobileNetV4 frente a InceptionNeXt

Márgenes: QWK −0.025; sensibilidad referible −5.0 pp.

| Decodificación | Dif. QWK | IC 95 % | Estado QWK | Dif. sens. (pp) | IC 95 % (pp) | Estado sens. | Conclusión |
|---|---|---|---|---|---|---|---|
| argmax (principal) | -0.0309 | [-0.0380, -0.0236] | no concluyente | -4.7 | [-6.0, -3.4] | no concluyente | **no concluyente** |
| ordinal | -0.0209 | [-0.0265, -0.0155] | no concluyente | -0.9 | [-1.9, 0.0] | no inferior | **no concluyente** |

## 6. Costo (512 × 512, capa de 5 salidas)

| Red | Parámetros (M) | GMACs | Fracción de GMACs de InceptionNeXt (%) | GPU lote 1 (ms) | GPU lote 16 (img/s) | CPU 4 hilos (ms) | Memoria GPU lote 1 / 16 (GB) | Ordinal (µs/imagen) |
|---|---|---|---|---|---|---|---|---|
| MobileNetV4-Conv-Small | 2.50 | 0.96 | 4.4 | 5.32 | 3033.52 | 14.68 | 0.04 / 0.30 | 0.01 |
| InceptionNeXt-Tiny | 25.76 | 21.86 | 100.0 | 11.62 | 346.71 | 201.06 | 0.18 / 0.82 | 0.01 |
| ResNet-50 | 23.52 | 21.35 | 97.7 | 5.52 | 474.23 | 177.67 | 0.16 / 0.59 | 0.01 |

### 6.1 Segundos por mapa (mediana, sin los 10 primeros mapas de cada modelo)

| Red | Método | Argmax (s) | Ordinal (s) | Curva AOPC argmax (s) |
|---|---|---|---|---|
| MobileNetV4-Conv-Small | Grad-CAM | 0.01 | 0.01 | 0.02 |
| MobileNetV4-Conv-Small | Grad-CAM++ | 0.01 | 0.01 | 0.02 |
| MobileNetV4-Conv-Small | SmoothGrad | 0.15 | 0.15 | 0.02 |
| InceptionNeXt-Tiny | Grad-CAM | 0.01 | 0.01 | 0.15 |
| InceptionNeXt-Tiny | Grad-CAM++ | 0.01 | 0.01 | 0.15 |
| InceptionNeXt-Tiny | SmoothGrad | 0.30 | 0.30 | 0.15 |
| ResNet-50 | Grad-CAM | 0.01 | 0.01 | 0.12 |
| ResNet-50 | Grad-CAM++ | 0.01 | 0.01 | 0.12 |
| ResNet-50 | SmoothGrad | 0.30 | 0.30 | 0.12 |

Grad-CAM y Grad-CAM++ salen de la misma pasada hacia atrás: comparten el tiempo.

## 7. Fiabilidad de los métodos (partición 1, semilla 42, argmax)

### 7.1 Control con etiquetas permutadas (plan 1.1: épocas fijas, tasas del original, última época)

| Red | QWK prueba control | QWK prueba original | Épocas |
|---|---|---|---|
| MobileNetV4-Conv-Small | -0.1329 | 0.8545 | 13 |
| InceptionNeXt-Tiny | -0.1194 | 0.9187 | 14 |
| ResNet-50 | -0.0953 | 0.9194 | 13 |

### 7.2 Pruebas de aleatorización (mediana de Spearman, mapas 64 × 64; umbral 0.5)

| Red | Método | Pesos | Etiquetas | Pesos (retina) | Etiquetas (retina) | Mapas entrenado constantes | Aleatorizados constantes (pesos / etiquetas) | Fiable |
|---|---|---|---|---|---|---|---|---|
| MobileNetV4-Conv-Small | Grad-CAM | 0.0000 | 0.1237 | 0.0000 | 0.0283 | 0 | 237 / 0 | sí |
| MobileNetV4-Conv-Small | Grad-CAM++ | 0.2996 | 0.5194 | 0.0332 | 0.4087 | 0 | 0 / 0 | no |
| MobileNetV4-Conv-Small | SmoothGrad | -0.2363 | 0.2073 | -0.2241 | 0.1458 | 0 | 0 / 0 | sí |
| InceptionNeXt-Tiny | Grad-CAM | 0.0501 | -0.0016 | 0.0489 | -0.0177 | 0 | 0 / 0 | sí |
| InceptionNeXt-Tiny | Grad-CAM++ | 0.0239 | 0.0860 | 0.0006 | 0.0103 | 0 | 103 / 0 | sí |
| InceptionNeXt-Tiny | SmoothGrad | -0.0035 | 0.6340 | -0.0071 | 0.3313 | 0 | 0 / 0 | no |
| ResNet-50 | Grad-CAM | -0.4364 | -0.0273 | -0.2214 | -0.0754 | 0 | 1 / 0 | sí |
| ResNet-50 | Grad-CAM++ | -0.5190 | 0.3023 | -0.1823 | 0.1547 | 0 | 0 / 0 | sí |
| ResNet-50 | SmoothGrad | 0.0462 | 0.1808 | 0.0308 | 0.1272 | 0 | 0 / 0 | sí |

## 8. Calidad de la explicación

Dice y exhaustividad sobre las 310 imágenes con lesión; AOPC sobre las 349. Por imagen: promedio de 15 modelos (AOPC: 15). **AOPC en probabilidad** con argmax y **en grados de ĝ** con ordinal.

### Dice (media ± DE; mediana)

| Red | Método | Argmax | Ordinal |
|---|---|---|---|
| MobileNetV4-Conv-Small | Grad-CAM | 0.0226 ± 0.0529; 0.0025 | 0.0446 ± 0.0658; 0.0152 |
| MobileNetV4-Conv-Small | Grad-CAM++ | 0.0418 ± 0.0630; 0.0148 | 0.0478 ± 0.0694; 0.0165 |
| MobileNetV4-Conv-Small | SmoothGrad | 0.0107 ± 0.0184; 0.0035 | 0.0110 ± 0.0190; 0.0034 |
| InceptionNeXt-Tiny | Grad-CAM | 0.0200 ± 0.0432; 0.0028 | 0.0464 ± 0.0688; 0.0170 |
| InceptionNeXt-Tiny | Grad-CAM++ | 0.0200 ± 0.0426; 0.0031 | 0.0460 ± 0.0685; 0.0164 |
| InceptionNeXt-Tiny | SmoothGrad | 0.0068 ± 0.0124; 0.0024 | 0.0068 ± 0.0130; 0.0024 |
| ResNet-50 | Grad-CAM | 0.0160 ± 0.0371; 0.0019 | 0.0324 ± 0.0509; 0.0110 |
| ResNet-50 | Grad-CAM++ | 0.0206 ± 0.0405; 0.0040 | 0.0384 ± 0.0588; 0.0138 |
| ResNet-50 | SmoothGrad | 0.0219 ± 0.0371; 0.0073 | 0.0217 ± 0.0346; 0.0079 |
| Referencia | 10 % al azar | 0.0076 | 0.0076 |
| Referencia | Techo | 0.0761 | 0.0761 |

### Exhaustividad (media ± DE; mediana)

| Red | Método | Argmax | Ordinal |
|---|---|---|---|
| MobileNetV4-Conv-Small | Grad-CAM | 0.1870 ± 0.1692; 0.1405 | 0.6034 ± 0.2955; 0.6517 |
| MobileNetV4-Conv-Small | Grad-CAM++ | 0.5228 ± 0.2684; 0.5508 | 0.6362 ± 0.2872; 0.6879 |
| MobileNetV4-Conv-Small | SmoothGrad | 0.1361 ± 0.0793; 0.1158 | 0.1373 ± 0.0860; 0.1141 |
| InceptionNeXt-Tiny | Grad-CAM | 0.2055 ± 0.1872; 0.1674 | 0.6634 ± 0.2961; 0.7602 |
| InceptionNeXt-Tiny | Grad-CAM++ | 0.2110 ± 0.1851; 0.1805 | 0.6542 ± 0.2959; 0.7372 |
| InceptionNeXt-Tiny | SmoothGrad | 0.1174 ± 0.0909; 0.0893 | 0.1134 ± 0.0896; 0.0912 |
| ResNet-50 | Grad-CAM | 0.1605 ± 0.1504; 0.1313 | 0.4455 ± 0.2768; 0.4210 |
| ResNet-50 | Grad-CAM++ | 0.2387 ± 0.1936; 0.2097 | 0.5222 ± 0.2845; 0.5058 |
| ResNet-50 | SmoothGrad | 0.2851 ± 0.1801; 0.2506 | 0.2987 ± 0.1907; 0.2569 |
| Referencia | 10 % al azar | 0.1000 | 0.1000 |
| Referencia | Techo | 1.0000 | 1.0000 |

### AOPC (media ± DE; mediana)

| Red | Método | Argmax | Ordinal |
|---|---|---|---|
| MobileNetV4-Conv-Small | Grad-CAM | 0.5078 ± 0.1997; 0.5004 | -0.2669 ± 0.7342; -0.4867 |
| MobileNetV4-Conv-Small | Grad-CAM++ | 0.4706 ± 0.2487; 0.4558 | -0.2709 ± 0.7515; -0.4566 |
| MobileNetV4-Conv-Small | SmoothGrad | 0.3765 ± 0.1298; 0.3662 | -0.5530 ± 0.9285; -0.7508 |
| InceptionNeXt-Tiny | Grad-CAM | 0.5147 ± 0.1007; 0.5174 | -0.3891 ± 0.6983; -0.6747 |
| InceptionNeXt-Tiny | Grad-CAM++ | 0.5180 ± 0.1035; 0.5241 | -0.4597 ± 0.7071; -0.7552 |
| InceptionNeXt-Tiny | SmoothGrad | 0.4427 ± 0.0853; 0.4415 | -0.8276 ± 0.7589; -1.0930 |
| ResNet-50 | Grad-CAM | 0.4717 ± 0.3131; 0.4836 | -0.0507 ± 0.6055; -0.2146 |
| ResNet-50 | Grad-CAM++ | 0.4326 ± 0.3499; 0.4415 | -0.1514 ± 0.7105; -0.2379 |
| ResNet-50 | SmoothGrad | 0.5895 ± 0.1341; 0.6090 | -1.1086 ± 0.8898; -1.2569 |

### 8.1 Mapas vacíos

| Red | Método | Argmax | Ordinal |
|---|---|---|---|
| MobileNetV4-Conv-Small | Grad-CAM | 0 | 0 |
| MobileNetV4-Conv-Small | Grad-CAM++ | 0 | 0 |
| MobileNetV4-Conv-Small | SmoothGrad | 0 | 0 |
| InceptionNeXt-Tiny | Grad-CAM | 0 | 0 |
| InceptionNeXt-Tiny | Grad-CAM++ | 0 | 0 |
| InceptionNeXt-Tiny | SmoothGrad | 0 | 0 |
| ResNet-50 | Grad-CAM | 0 | 0 |
| ResNet-50 | Grad-CAM++ | 0 | 0 |
| ResNet-50 | SmoothGrad | 0 | 0 |

## 9. Comparaciones de explicación (Wilcoxon pareada bilateral; Holm dentro de cada métrica)

| Métrica | Comparación | Método | Decodificación | n | Mediana A | Mediana B | Mediana de la diferencia | r de rangos | p | p Holm |
|---|---|---|---|---|---|---|---|---|---|---|
| dice | MobileNetV4 − InceptionNeXt | Grad-CAM | argmax | 310 | 0.0025 | 0.0028 | 0.0000 | 0.0159 | 0.8145 | 0.8145 |
| dice | MobileNetV4 − InceptionNeXt | Grad-CAM | ordinal | 310 | 0.0152 | 0.0170 | -0.0003 | -0.3358 | <0.0001 | <0.0001 |
| dice | MobileNetV4 − ResNet-50 | Grad-CAM | argmax | 310 | 0.0025 | 0.0019 | 0.0001 | 0.3327 | <0.0001 | <0.0001 |
| dice | MobileNetV4 − ResNet-50 | Grad-CAM | ordinal | 310 | 0.0152 | 0.0110 | 0.0030 | 0.8111 | <0.0001 | <0.0001 |
| dice | MobileNetV4 − ResNet-50 | SmoothGrad | argmax | 310 | 0.0035 | 0.0073 | -0.0036 | -0.9051 | <0.0001 | <0.0001 |
| dice | MobileNetV4 − ResNet-50 | SmoothGrad | ordinal | 310 | 0.0034 | 0.0079 | -0.0039 | -0.9231 | <0.0001 | <0.0001 |
| dice | InceptionNeXt − ResNet-50 | Grad-CAM | argmax | 310 | 0.0028 | 0.0019 | 0.0001 | 0.3120 | <0.0001 | <0.0001 |
| dice | InceptionNeXt − ResNet-50 | Grad-CAM | ordinal | 310 | 0.0170 | 0.0110 | 0.0041 | 0.8784 | <0.0001 | <0.0001 |
| dice | InceptionNeXt − ResNet-50 | Grad-CAM++ | argmax | 310 | 0.0031 | 0.0040 | -0.0000 | -0.1019 | 0.1340 | 0.2679 |
| dice | InceptionNeXt − ResNet-50 | Grad-CAM++ | ordinal | 310 | 0.0164 | 0.0138 | 0.0021 | 0.6789 | <0.0001 | <0.0001 |
| exhaustividad | MobileNetV4 − InceptionNeXt | Grad-CAM | argmax | 310 | 0.1405 | 0.1674 | 0.0000 | -0.0829 | 0.2204 | 0.2204 |
| exhaustividad | MobileNetV4 − InceptionNeXt | Grad-CAM | ordinal | 310 | 0.6517 | 0.7602 | -0.0305 | -0.4222 | <0.0001 | <0.0001 |
| exhaustividad | MobileNetV4 − ResNet-50 | Grad-CAM | argmax | 310 | 0.1405 | 0.1313 | 0.0176 | 0.2397 | 0.0004 | 0.0012 |
| exhaustividad | MobileNetV4 − ResNet-50 | Grad-CAM | ordinal | 310 | 0.6517 | 0.4210 | 0.1308 | 0.8004 | <0.0001 | <0.0001 |
| exhaustividad | MobileNetV4 − ResNet-50 | SmoothGrad | argmax | 310 | 0.1158 | 0.2506 | -0.1289 | -0.9269 | <0.0001 | <0.0001 |
| exhaustividad | MobileNetV4 − ResNet-50 | SmoothGrad | ordinal | 310 | 0.1141 | 0.2569 | -0.1357 | -0.9479 | <0.0001 | <0.0001 |
| exhaustividad | InceptionNeXt − ResNet-50 | Grad-CAM | argmax | 310 | 0.1674 | 0.1313 | 0.0244 | 0.3288 | <0.0001 | <0.0001 |
| exhaustividad | InceptionNeXt − ResNet-50 | Grad-CAM | ordinal | 310 | 0.7602 | 0.4210 | 0.1851 | 0.9001 | <0.0001 | <0.0001 |
| exhaustividad | InceptionNeXt − ResNet-50 | Grad-CAM++ | argmax | 310 | 0.1805 | 0.2097 | -0.0003 | -0.1823 | 0.0073 | 0.0147 |
| exhaustividad | InceptionNeXt − ResNet-50 | Grad-CAM++ | ordinal | 310 | 0.7372 | 0.5058 | 0.1084 | 0.7138 | <0.0001 | <0.0001 |
| aopc | MobileNetV4 − InceptionNeXt | Grad-CAM | argmax | 349 | 0.5004 | 0.5174 | -0.0134 | -0.0339 | 0.5826 | 0.5826 |
| aopc | MobileNetV4 − InceptionNeXt | Grad-CAM | ordinal | 349 | -0.4867 | -0.6747 | 0.0895 | 0.3620 | <0.0001 | <0.0001 |
| aopc | MobileNetV4 − ResNet-50 | Grad-CAM | argmax | 349 | 0.5004 | 0.4836 | -0.0350 | 0.1029 | 0.0956 | 0.1912 |
| aopc | MobileNetV4 − ResNet-50 | Grad-CAM | ordinal | 349 | -0.4867 | -0.2146 | -0.2792 | -0.6696 | <0.0001 | <0.0001 |
| aopc | MobileNetV4 − ResNet-50 | SmoothGrad | argmax | 349 | 0.3662 | 0.6090 | -0.2281 | -0.9588 | <0.0001 | <0.0001 |
| aopc | MobileNetV4 − ResNet-50 | SmoothGrad | ordinal | 349 | -0.7508 | -1.2569 | 0.5525 | 0.9515 | <0.0001 | <0.0001 |
| aopc | InceptionNeXt − ResNet-50 | Grad-CAM | argmax | 349 | 0.5174 | 0.4836 | 0.0085 | 0.1723 | 0.0053 | 0.0159 |
| aopc | InceptionNeXt − ResNet-50 | Grad-CAM | ordinal | 349 | -0.6747 | -0.2146 | -0.3330 | -0.8104 | <0.0001 | <0.0001 |
| aopc | InceptionNeXt − ResNet-50 | Grad-CAM++ | argmax | 349 | 0.5241 | 0.4415 | 0.0385 | 0.3115 | <0.0001 | <0.0001 |
| aopc | InceptionNeXt − ResNet-50 | Grad-CAM++ | ordinal | 349 | -0.7552 | -0.2379 | -0.2175 | -0.7227 | <0.0001 | <0.0001 |

Excluidas por fiabilidad: InceptionNeXt − ResNet-50 (SmoothGrad); MobileNetV4 − InceptionNeXt (Grad-CAM++); MobileNetV4 − InceptionNeXt (SmoothGrad); MobileNetV4 − ResNet-50 (Grad-CAM++).

### 9.1 Ordinal − argmax (secundaria, OE4)

| Métrica | Red | Método | n | Mediana de la diferencia | r de rangos | p | p Holm |
|---|---|---|---|---|---|---|---|
| dice | MobileNetV4-Conv-Small | Grad-CAM | 310 | 0.0063 | 0.8055 | <0.0001 | <0.0001 |
| dice | MobileNetV4-Conv-Small | SmoothGrad | 310 | 0.0000 | 0.1896 | 0.0041 | 0.0082 |
| dice | InceptionNeXt-Tiny | Grad-CAM | 310 | 0.0080 | 0.8916 | <0.0001 | <0.0001 |
| dice | InceptionNeXt-Tiny | Grad-CAM++ | 310 | 0.0076 | 0.8969 | <0.0001 | <0.0001 |
| dice | ResNet-50 | Grad-CAM | 310 | 0.0047 | 0.7837 | <0.0001 | <0.0001 |
| dice | ResNet-50 | Grad-CAM++ | 310 | 0.0040 | 0.8432 | <0.0001 | <0.0001 |
| dice | ResNet-50 | SmoothGrad | 310 | 0.0000 | 0.1722 | 0.0089 | 0.0089 |
| exhaustividad | MobileNetV4-Conv-Small | Grad-CAM | 310 | 0.4086 | 0.9117 | <0.0001 | <0.0001 |
| exhaustividad | MobileNetV4-Conv-Small | SmoothGrad | 310 | 0.0009 | 0.0424 | 0.5214 | 0.5214 |
| exhaustividad | InceptionNeXt-Tiny | Grad-CAM | 310 | 0.4647 | 0.9569 | <0.0001 | <0.0001 |
| exhaustividad | InceptionNeXt-Tiny | Grad-CAM++ | 310 | 0.4597 | 0.9557 | <0.0001 | <0.0001 |
| exhaustividad | ResNet-50 | Grad-CAM | 310 | 0.2466 | 0.8576 | <0.0001 | <0.0001 |
| exhaustividad | ResNet-50 | Grad-CAM++ | 310 | 0.2169 | 0.8908 | <0.0001 | <0.0001 |
| exhaustividad | ResNet-50 | SmoothGrad | 310 | 0.0070 | 0.3315 | <0.0001 | <0.0001 |

## 10. Figuras disponibles

- `resultados_v3\12_analisis\figuras\fiabilidad.png`
- `resultados_v3\12_analisis\figuras\mapas_ejemplos_argmax.png`
- `resultados_v3\12_analisis\figuras\mapas_ejemplos_ordinal.png`
- `resultados_v3\12_analisis\figuras\matrices_confusion.png`
- `resultados_v3\12_analisis\figuras\qwk_vs_gmacs.png`

Tablas LaTeX (coma decimal): `aopc.tex`, `costo.tex`, `desempeno.tex`, `dice.tex`, `exhaustividad.tex`, `fiabilidad.tex` en `resultados_v3\12_analisis\tablas\`.

## 11. Correcciones del protocolo registradas

- **Plan 1.1:** el control con etiquetas permutadas se entrena un número fijo de épocas (las del original), con la secuencia de tasas del original, y se guarda la última época.
- **Plan 1.2:** la capa final de 5 salidas se reinicializa con `nn.Linear.reset_parameters()` en las tres redes (timm inicializaba la de MobileNetV4 con pesos 10-20 veces mayores; pérdida inicial 5.47 frente a 1.63). Piloto y plan 1.1 archivados en `resultados_v3\_descartado_piloto_plan_1.1\`.
- Pesos de ResNet-50: `resnet50.tv_in1k` (los mismos de la v2). GMACs de MobileNetV4 a 224 aceptados al redondear (0.186 frente a 0.2 publicado).
- AOPC: los 15 modelos por red (sin límite de horas).
