# Modelos publicados

Hay un modelo por red: el de la **partición 1 con la semilla 42**. Son los que aparecen en las pruebas de fiabilidad (notebook 11) y en las figuras de mapas (notebook 13). Los 45 modelos del experimento (3 redes × 3 semillas × 5 particiones) se generan con el notebook 07.

Los archivos están en **Git LFS** porque superan el límite de 100 MB de GitHub (ver `.gitattributes`). Para clonarlos: `git lfs install` y después `git clone`.

| Archivo | Red (timm) | Mejor época | QWK validación | QWK prueba | Sens. / esp. referible (prueba) | SHA-256 |
|---|---|---|---|---|---|---|
| `mobilenetv4_small_s42_f1.pt` | `mobilenetv4_conv_small.e2400_r224_in1k` | 8 | 0.9009 | 0.8545 | 0.852 / 0.941 | `c6b93a629468f6e12c7daeddfed760081a549c92de67b5ace1ae70fa9100c509` |
| `inceptionnext_tiny_s42_f1.pt` | `inception_next_tiny.sail_in1k` | 9 | 0.9479 | 0.9187 | 0.937 / 0.913 | `37d8608c3fc8a5c69e77f5804039a7fdcffa2fc79569e55d12b38fdfe1d2a0fa` |
| `resnet50_s42_f1.pt` | `resnet50.tv_in1k` | 8 | 0.9347 | 0.9194 | 0.874 / 0.962 | `cbfcb851fcc1639765ba5e84b00d20105f0de0329a3e47a3e461f0f9f087206e` |

La prueba es la partición 1 de APTOS 2019 (695 imágenes), con decodificación argmax. RD referible = grado ≥ 2. Las cifras salen de `referencia/07_entrenamiento/resumen_corridas.csv`.

## Decodificación ordinal

Se calcula el grado esperado ĝ = Σ k · p_k y se corta con 4 umbrales, optimizados en la validación de la misma corrida (`referencia/08_desempeno/umbrales_ordinales.csv`):

| Red | u1 | u2 | u3 | u4 |
|---|---|---|---|---|
| MobileNetV4 | 0.60 | 1.61 | 2.57 | 3.86 |
| InceptionNeXt | 1.04 | 1.64 | 2.71 | 3.50 |
| ResNet-50 | 0.59 | 1.22 | 2.65 | 3.33 |

## Uso

Cada archivo es un `state_dict` de PyTorch. La entrada es la foto preprocesada como en el notebook 01: se recorta el fondo negro, se rellena a cuadrado y se lleva a 512 × 512 con Lanczos, en RGB. Se divide por 255 y se normaliza con la media y la desviación de ImageNet (`pretrained_cfg` de timm).

```python
import sys, numpy as np, torch
from PIL import Image
sys.path.insert(0, "codigo")
import rd_comun_v3 as rd

red, nombre_timm = "resnet50", "resnet50.tv_in1k"
umbrales = [0.59, 1.22, 2.65, 3.33]

modelo = rd.construir_modelo(nombre_timm, pretrained=False)
modelo.load_state_dict(torch.load(f"modelos/{red}_s42_f1.pt", map_location="cpu", weights_only=True))
modelo.eval()
normalizar = rd.Normalizador.de_modelo(modelo)

foto = np.array(Image.open("trabajo/aptos_512/<id>.png").convert("RGB"))       # 512 × 512 preprocesada
x = normalizar(torch.from_numpy(foto).permute(2, 0, 1)[None])
with torch.no_grad():
    p = torch.softmax(modelo(x).float(), dim=1).numpy()
grado_argmax = int(p.argmax(1)[0])
grado_ordinal = int(rd.aplicar_umbrales(rd.grado_esperado(p), umbrales)[0])
```

Son modelos de investigación y no están validados para uso clínico.
