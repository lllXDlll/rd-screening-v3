"""
rd_comun_v3.py - Funciones comunes del experimento v3 (PC con Windows 11 y RTX 4070 Super).

Copia extendida de codigo/rd_comun.py (v2), que no se edita para que la v2 siga siendo reproducible.
Diseño: experimentov2.0/plan_experimentos_v3.md (plan 1.0, 13/12/2026).

Cambios frente a rd_comun.py:
- Redes de timm (MobileNetV4-Conv-Small, InceptionNeXt-Tiny, ResNet-50) con la normalización de cada modelo
  (model.pretrained_cfg), en vez de torchvision con la de ImageNet fija.
- La semilla es un argumento (42, 43, 44); en la v2 era siempre 42.
- Registro previo: plan_v3.json con su hash SHA-256; todos los notebooks lo verifican al iniciar.
- Explicación: Grad-CAM y Grad-CAM++ (una sola pasada hacia atrás) y SmoothGrad. Sin SHAP, Occlusion,
  dilatación ni volteos.
- entorno.json registra también timm, el driver de la GPU y la CPU.

Lo que no cambia (idéntico a la v2): aumento de datos, métricas de desempeño, decodificación ordinal,
rangos del mapa, Dice, exhaustividad, curva de perturbación (AOPC), Spearman, bootstrap, Wilcoxon y Holm.
"""
import os
import json
import time
import random
import hashlib
import zipfile
import platform
import subprocess
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision
from sklearn.metrics import f1_score, accuracy_score, recall_score
from scipy import stats

# =====================================================================
# Constantes del protocolo (iguales para las tres redes)
# =====================================================================
SEMILLA = 42                      # semilla de las particiones, el bootstrap y las permutaciones
SEMILLAS = (42, 43, 44)           # semillas de entrenamiento
TAMANO = 512
N_CLASES = 5
CLASES = ["Sin RD", "Leve", "Moderada", "Severa", "Proliferativa"]
GRADO_REFERIBLE = 2
GPU_ESPERADA = "4070"

REDES = ("mobilenetv4_small", "inceptionnext_tiny", "resnet50")
NOMBRES_LEGIBLES = {"mobilenetv4_small": "MobileNetV4-Conv-Small",
                    "inceptionnext_tiny": "InceptionNeXt-Tiny",
                    "resnet50": "ResNet-50"}

# Explicación (plan, sección 3)
METODOS = ("gradcam", "gradcampp", "smoothgrad")
DECODIFICACIONES = ("argmax", "ordinal")
FRACCION_DESTACADA = 0.10         # región A: 10% de píxeles de mayor valor
PASO_PERTURBACION = 0.02          # AOPC: se tapa de a 2% (50 pasos)
SMOOTHGRAD_COPIAS = 25
SMOOTHGRAD_SIGMA = 0.15           # fracción de (máximo - mínimo) de la imagen normalizada
SMOOTHGRAD_LOTE = 5               # copias por pasada en la GPU
LADO_SPEARMAN = 64


# =====================================================================
# Rutas, archivos y entorno
# =====================================================================
def rutas(base_v3, base_datos):
    """base_v3: carpeta de esta versión (experimentov2.0). base_datos: carpeta del proyecto (C:\\RD_Screening),
    de donde se LEEN los datos preprocesados y las particiones de la v2 (no se regeneran ni se escriben)."""
    j = os.path.join
    res = j(base_v3, "resultados_v3")
    return {
        "base_v3": base_v3,
        "base_datos": base_datos,
        # Entradas de la v2 (solo lectura)
        "zip_aptos": j(base_datos, "datos", "aptos_512.zip"),
        "conjuntos": j(base_datos, "datos", "particiones", "conjuntos_por_iteracion.csv"),
        "pesos": j(base_datos, "datos", "particiones", "pesos_clase.csv"),
        "zip_tjdr": j(base_datos, "datos", "tjdr_512.zip"),
        "tjdr_registro": j(base_datos, "datos", "tjdr_registro.csv"),
        "trabajo": j(base_datos, "trabajo"),
        "aptos_512": j(base_datos, "trabajo", "aptos_512"),
        "tjdr_512": j(base_datos, "trabajo", "tjdr_512"),
        "res_entrenamiento_v2": j(base_datos, "resultados", "entrenamiento"),
        # Salidas de la v3
        "modelos": j(base_v3, "modelos_v3"),
        "checkpoints": j(base_v3, "checkpoints_v3"),
        "resultados": res,
        "plan": j(res, "plan_v3.json"),
        "plan_sha": j(res, "plan_v3.sha256"),
        "res_verificacion": j(res, "06_verificacion"),
        "res_entrenamiento": j(res, "07_entrenamiento"),
        "res_desempeno": j(res, "08_desempeno"),
        "res_costo": j(res, "09_costo"),
        "res_explicaciones": j(res, "10_explicaciones"),
        "res_fiabilidad": j(res, "11_fiabilidad"),
        "res_analisis": j(res, "12_analisis"),
    }


def guardar_json(objeto, ruta):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    tmp = ruta + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(objeto, f, indent=2, ensure_ascii=False)
    os.replace(tmp, ruta)


def leer_json(ruta):
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def guardar_atomico(objeto, ruta):
    """Guarda en un temporal y renombra: un corte a mitad de la escritura no daña el archivo anterior."""
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    tmp = ruta + ".tmp"
    torch.save(objeto, tmp)
    os.replace(tmp, ruta)


def fijar_semilla(semilla=SEMILLA):
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def dispositivo():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sincronizar(disp):
    if disp.type == "cuda":
        torch.cuda.synchronize()


def verificar_gpu():
    """El protocolo exige la misma GPU (RTX 4070 Super) para entrenar y medir costos."""
    assert torch.cuda.is_available(), "PyTorch no ve la GPU. Revisa que esté instalada la versión con CUDA."
    nombre = torch.cuda.get_device_name(0)
    assert GPU_ESPERADA in nombre, f"GPU detectada: {nombre}. El protocolo exige la RTX {GPU_ESPERADA} Super."
    libre, total = torch.cuda.mem_get_info()
    return {"gpu": nombre, "vram_total_gb": round(total / 1e9, 2), "vram_libre_gb": round(libre / 1e9, 2)}


def _driver_gpu():
    try:
        salida = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=20)
        return salida.stdout.strip().splitlines()[0] if salida.returncode == 0 else None
    except Exception:
        return None


def _modelo_cpu():
    if platform.system() == "Windows":
        try:
            import winreg
            clave = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(clave, "ProcessorNameString")[0].strip()
        except Exception:
            pass
    return platform.processor()


def _cudnn():
    try:
        return torch.backends.cudnn.version()
    except Exception:        # sin GPU visible
        return None


def info_entorno():
    import timm
    disp = dispositivo()
    return {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "sistema": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "timm": timm.__version__,
        "cuda": torch.version.cuda,
        "cudnn": _cudnn(),
        "gpu": torch.cuda.get_device_name(0) if disp.type == "cuda" else "cpu",
        "driver_gpu": _driver_gpu() if disp.type == "cuda" else None,
        "cpu": _modelo_cpu(),
        "nucleos_cpu": os.cpu_count(),
    }


def descomprimir(ruta_zip, destino_padre, carpeta_esperada):
    """Abre el zip con Python (Windows no trae 'unzip'). Si ya está descomprimido, no hace nada."""
    if os.path.isdir(carpeta_esperada) and len(os.listdir(carpeta_esperada)) > 0:
        return
    os.makedirs(destino_padre, exist_ok=True)
    with zipfile.ZipFile(ruta_zip) as z:
        z.extractall(destino_padre)
    assert os.path.isdir(carpeta_esperada), f"El zip no contiene la carpeta esperada {carpeta_esperada}"


def cargar_imagenes(carpeta, ids, tamano=TAMANO, modo="RGB"):
    """Carga PNG en un arreglo uint8 (N, H, W, 3) usando hilos (funciona igual en Windows)."""
    def leer(i):
        return np.asarray(Image.open(os.path.join(carpeta, f"{i}.png")).convert(modo), dtype=np.uint8)
    forma = (len(ids), tamano, tamano, 3) if modo == "RGB" else (len(ids), tamano, tamano)
    salida = np.empty(forma, dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=8) as ej:
        for k, img in enumerate(ej.map(leer, ids)):
            assert img.shape == forma[1:], f"Tamaño inesperado en {ids[k]}: {img.shape}"
            salida[k] = img
    return salida


# =====================================================================
# Registro previo: plan_v3.json y su hash
# =====================================================================
def sha256_archivo(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def registrar_plan(plan, R):
    """Escribe plan_v3.json y plan_v3.sha256. Se niega si el plan ya existe: una vez registrado no se
    reescribe (para cambiarlo antes de entrenar hay que borrar a mano los dos archivos y dejar constancia)."""
    if os.path.exists(R["plan"]) or os.path.exists(R["plan_sha"]):
        raise RuntimeError(f"El plan ya está registrado en {R['plan']}. No se reescribe.")
    guardar_json(plan, R["plan"])
    digest = sha256_archivo(R["plan"])
    with open(R["plan_sha"], "w", encoding="utf-8") as f:
        f.write(f"{digest}  plan_v3.json\n")
    return digest


def cargar_plan(R):
    """Lee plan_v3.json y verifica su hash. Si no coincide, se detiene (regla 3 del plan)."""
    if not (os.path.exists(R["plan"]) and os.path.exists(R["plan_sha"])):
        raise RuntimeError("Falta plan_v3.json o plan_v3.sha256. Ejecuta primero el notebook 06.")
    with open(R["plan_sha"], encoding="utf-8") as f:
        esperado = f.read().split()[0].strip().lower()
    real = sha256_archivo(R["plan"])
    if real != esperado:
        raise RuntimeError(f"El hash de plan_v3.json no coincide (esperado {esperado}, real {real}). "
                           "El plan registrado fue modificado: detente y revisa antes de seguir.")
    plan = leer_json(R["plan"])
    plan["_sha256"] = real
    return plan


# =====================================================================
# Redes (timm)
# =====================================================================
def nombre_timm(plan, red):
    return plan["redes"][red]


INICIALIZACION_CAPA_FINAL = "nn.Linear.reset_parameters() de PyTorch (por defecto), igual en las tres redes"


def construir_modelo(nombre, pretrained=True):
    """timm.create_model(nombre, pretrained, num_classes=5): solo se cambia la capa final (sin capas nuevas).
    drop_rate y drop_path_rate quedan con los valores por defecto de timm.

    Plan 1.2: la capa final de 5 salidas se reinicializa con la inicialización por defecto de PyTorch
    (nn.Linear.reset_parameters), la misma para las tres redes y controlada por la semilla. Motivo: timm usa
    una regla distinta por familia; en MobileNetV4 (regla de EfficientNet, U(±1/sqrt(5))) daba pesos 10-20
    veces mayores que en las otras redes (pérdida inicial 5.47 frente a 1.63) y frenaba el ajuste fino.
    Al cargar pesos entrenados (pretrained=False) la reinicialización no tiene efecto: se sobrescribe."""
    import timm
    modelo = timm.create_model(nombre, pretrained=pretrained, num_classes=N_CLASES)
    capa = modelo.get_classifier()
    assert isinstance(capa, torch.nn.Linear) and capa.out_features == N_CLASES, f"Capa final inesperada: {capa}"
    capa.reset_parameters()
    return modelo


@torch.no_grad()
def diagnostico_capa_final(modelo, x_norm, y):
    """Desviación de los pesos de la capa final, |logit| medio y entropía cruzada inicial sobre un lote."""
    capa = modelo.get_classifier()
    logits = modelo.eval()(x_norm).float()
    return {"peso_desviacion": float(capa.weight.std()), "logit_abs_medio": float(logits.abs().mean()),
            "entropia_cruzada_inicial": float(F.cross_entropy(logits, y.to(logits.device)))}


def regularizacion_timm(modelo):
    """drop_rate y drop_path_rate efectivos (por defecto de timm), para config.json."""
    caminos = [m.drop_prob for m in modelo.modules() if type(m).__name__ == "DropPath"]
    return {"drop_rate": float(getattr(modelo, "drop_rate", 0.0) or 0.0),
            "drop_path_rate_maximo": float(max(caminos)) if caminos else 0.0,
            "modulos_drop_path": len(caminos)}


def normalizacion_de(modelo):
    """mean y std del preentrenamiento, leídos de model.pretrained_cfg."""
    cfg = modelo.pretrained_cfg
    return tuple(float(v) for v in cfg["mean"]), tuple(float(v) for v in cfg["std"])


def capa_gradcam(modelo, red):
    """Salida de la última etapa convolucional, antes del pooling global (plan, notebook 06 paso 4).
    MobileNetV4: el último bloque de 'blocks' (conv_head de timm va DESPUÉS del pooling, no sirve)."""
    if red == "resnet50":
        return modelo.layer4
    if red == "inceptionnext_tiny":
        return modelo.stages[-1]
    if red == "mobilenetv4_small":
        return modelo.blocks[-1]
    raise ValueError(f"Red desconocida: {red}")


def nombre_capa_gradcam(red):
    return {"resnet50": "layer4", "inceptionnext_tiny": "stages[-1]", "mobilenetv4_small": "blocks[-1]"}[red]


def contar_parametros(modelo):
    return sum(p.numel() for p in modelo.parameters())


def contar_gmacs(modelo, lado, disp=torch.device("cpu")):
    """GMACs con torch.utils.flop_counter.FlopCounterMode (MACs = FLOPs / 2), una imagen de lado × lado."""
    from torch.utils.flop_counter import FlopCounterMode
    modelo.eval()
    x = torch.zeros(1, 3, lado, lado, device=disp)
    with FlopCounterMode(display=False) as contador, torch.no_grad():
        modelo(x)
    return contador.get_total_flops() / 2e9


# =====================================================================
# Normalización y aumento de datos (en la GPU)
# =====================================================================
class Normalizador:
    """x (N, 3, H, W) con valores 0-255 -> float normalizado con el mean y std del modelo."""

    def __init__(self, media, desv):
        self.media, self.desv = tuple(media), tuple(desv)
        self._cache = {}

    def __call__(self, x):
        clave = x.device
        if clave not in self._cache:
            self._cache[clave] = (torch.tensor(self.media, device=x.device).view(1, 3, 1, 1),
                                  torch.tensor(self.desv, device=x.device).view(1, 3, 1, 1))
        m, s = self._cache[clave]
        return (x.float() / 255.0 - m) / s

    @classmethod
    def de_modelo(cls, modelo):
        return cls(*normalizacion_de(modelo))


def a_tensor(imagenes_nhwc, indices, disp):
    """Toma un lote del arreglo uint8 en memoria y lo pasa a la GPU como (N, 3, H, W)."""
    lote = torch.from_numpy(imagenes_nhwc[indices])
    return lote.to(disp, non_blocking=True).permute(0, 3, 1, 2)


def aumentar(x_uint8, generador):
    """Idéntico a la v2. Volteo horizontal y vertical (p = 0.5) y rotación uniforme de 0 a 360 grados con
    relleno negro, en ese orden. Los valores al azar salen de un generador en CPU con semilla."""
    n = x_uint8.shape[0]
    disp = x_uint8.device
    volteo_h = (torch.rand(n, generator=generador) < 0.5).to(disp).view(-1, 1, 1, 1)
    volteo_v = (torch.rand(n, generator=generador) < 0.5).to(disp).view(-1, 1, 1, 1)
    angulos = torch.rand(n, generator=generador) * 2 * np.pi
    x = x_uint8.float()
    x = torch.where(volteo_h, x.flip(3), x)
    x = torch.where(volteo_v, x.flip(2), x)
    cos, sen = torch.cos(angulos), torch.sin(angulos)
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 1, 0], theta[:, 1, 1] = cos, -sen, sen, cos
    malla = F.affine_grid(theta.to(disp), list(x.shape), align_corners=False)
    return F.grid_sample(x, malla, mode="bilinear", padding_mode="zeros", align_corners=False)


@torch.no_grad()
def predecir(modelo, normalizar, imagenes_nhwc, indices, disp, lote=32, amp=True):
    """Probabilidades por clase (N, 5) sin aumento de datos."""
    modelo.eval()
    salidas = []
    for ini in range(0, len(indices), lote):
        x = normalizar(a_tensor(imagenes_nhwc, indices[ini:ini + lote], disp))
        with torch.autocast(device_type=disp.type, dtype=torch.float16, enabled=amp and disp.type == "cuda"):
            logits = modelo(x)
        salidas.append(torch.softmax(logits.float(), dim=1).cpu())
    return torch.cat(salidas).numpy()


# =====================================================================
# Métricas de desempeño (idénticas a la v2)
# =====================================================================
def qwk(reales, predichos, n=N_CLASES):
    """Kappa cuadrático ponderado (equivale a cohen_kappa_score con weights='quadratic', más rápido)."""
    reales = np.asarray(reales, dtype=int)
    predichos = np.asarray(predichos, dtype=int)
    o = np.bincount(reales * n + predichos, minlength=n * n).reshape(n, n).astype(float)
    e = np.outer(o.sum(1), o.sum(0)) / o.sum()
    i, j = np.indices((n, n))
    w = (i - j) ** 2 / (n - 1) ** 2
    den = (w * e).sum()
    return 1.0 - (w * o).sum() / den if den > 0 else 0.0


def errores_dos_o_mas(reales, predichos):
    return float(np.mean(np.abs(np.asarray(reales) - np.asarray(predichos)) >= 2))


def calcular_metricas(reales, predichos, probabilidades=None):
    reales = np.asarray(reales, dtype=int)
    predichos = np.asarray(predichos, dtype=int)
    ref_r, ref_p = reales >= GRADO_REFERIBLE, predichos >= GRADO_REFERIBLE
    f1c = f1_score(reales, predichos, labels=range(N_CLASES), average=None, zero_division=0)
    sens = recall_score(reales, predichos, labels=range(N_CLASES), average=None, zero_division=0)
    m = {
        "qwk": float(qwk(reales, predichos)),
        "exactitud": float(accuracy_score(reales, predichos)),
        "f1_macro": float(f1_score(reales, predichos, average="macro", zero_division=0)),
        "errores_2_o_mas": errores_dos_o_mas(reales, predichos),
        "referible_sensibilidad": float(recall_score(ref_r, ref_p, zero_division=0)),
        "referible_especificidad": float(recall_score(~ref_r, ~ref_p, zero_division=0)),
        "f1_por_clase": {CLASES[c]: float(v) for c, v in enumerate(f1c)},
        "sensibilidad_por_clase": {CLASES[c]: float(v) for c, v in enumerate(sens)},
        "n": int(len(reales)),
    }
    if probabilidades is not None:
        p = np.clip(probabilidades[np.arange(len(reales)), reales], 1e-7, 1)
        m["perdida_sin_pesos"] = float(-np.log(p).mean())
    return m


# =====================================================================
# Decodificación ordinal (idéntica a la v2)
# =====================================================================
def grado_esperado(probabilidades):
    """g = suma de k * p_k."""
    return np.asarray(probabilidades) @ np.arange(N_CLASES)


def aplicar_umbrales(g, umbrales):
    return np.digitize(g, np.sort(umbrales)).astype(int)


def optimizar_umbrales(g_validacion, y_validacion, paso=0.01, max_vueltas=20):
    """Cuatro umbrales que maximizan el QWK en la validación. Búsqueda por coordenadas desde 0.5, 1.5, 2.5
    y 3.5 en una rejilla de 0.01; se repite hasta que ninguno mejora. Determinista."""
    rejilla = np.round(np.arange(0, N_CLASES - 1 + paso / 2, paso), 4)
    u = np.array([0.5, 1.5, 2.5, 3.5])
    mejor = qwk(y_validacion, aplicar_umbrales(g_validacion, u))
    for _ in range(max_vueltas):
        mejoro = False
        for i in range(len(u)):
            inf = u[i - 1] if i > 0 else -np.inf
            sup = u[i + 1] if i < len(u) - 1 else np.inf
            for c in rejilla[(rejilla > inf) & (rejilla < sup)]:
                prueba = u.copy()
                prueba[i] = c
                valor = qwk(y_validacion, aplicar_umbrales(g_validacion, prueba))
                if valor > mejor + 1e-12:
                    mejor, u, mejoro = valor, prueba, True
        if not mejoro:
            break
    return u


# =====================================================================
# Explicaciones
# =====================================================================
class Objetivo:
    """Qué salida se explica (igual que la v2).
    - argmax: el logit de la clase predicha (mapas) y su probabilidad (AOPC).
    - ordinal: el grado esperado g = suma k * p_k (mapas y AOPC).
    Los mapas se calculan en float32 (sin precisión mixta), como Grad-CAM en la v2."""

    def __init__(self, modelo, normalizar, ordinal):
        self.modelo = modelo
        self.normalizar = normalizar
        self.ordinal = ordinal
        self._k = None

    def _grado(self, logits):
        if self._k is None or self._k.device != logits.device:
            self._k = torch.arange(N_CLASES, device=logits.device, dtype=torch.float32)
        return (torch.softmax(logits.float(), dim=1) * self._k).sum(1)

    def escalar(self, logits, clase):
        """Salida explicada por muestra, (N,)."""
        return self._grado(logits) if self.ordinal else logits.float()[:, int(clase)]

    @torch.no_grad()
    def confianza(self, x_norm, clase, amp=True):
        """Valor que usa el AOPC: probabilidad de la clase (argmax) o grado esperado (ordinal)."""
        with torch.autocast(device_type=x_norm.device.type, dtype=torch.float16,
                            enabled=amp and x_norm.device.type == "cuda"):
            logits = self.modelo(x_norm)
        if self.ordinal:
            return self._grado(logits)
        return torch.softmax(logits.float(), dim=1)[:, int(clase)]


def mapas_cam(objetivo, capa, x_norm, clase):
    """Grad-CAM y Grad-CAM++ en una misma pasada hacia atrás sobre la capa dada. x_norm: (1, 3, H, W).
    Grad-CAM:   w_k = media espacial de dY/dA_k.
    Grad-CAM++: w_k = suma espacial de alfa * ReLU(dY/dA_k), alfa = g^2 / (2 g^2 + suma(A_k) g^3)
                (forma cerrada de Chattopadhay et al., 2018, la misma de pytorch-grad-cam).
    Ambos: ReLU de la suma ponderada de canales y ampliación bilineal a H × W. Devuelve (gradcam, gradcampp)."""
    guardado = {}
    gancho = capa.register_forward_hook(lambda m, i, o: guardado.__setitem__("A", o))
    try:
        logits = objetivo.modelo(x_norm)
        A = guardado["A"]
        y = objetivo.escalar(logits, clase).sum()
        g, = torch.autograd.grad(y, A)
    finally:
        gancho.remove()
    A, g = A.detach().float(), g.detach().float()
    # Grad-CAM
    w = g.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * A).sum(1, keepdim=True))
    # Grad-CAM++
    g2, g3 = g ** 2, g ** 3
    den = 2 * g2 + A.sum(dim=(2, 3), keepdim=True) * g3
    den = torch.where(den != 0, den, torch.ones_like(den))
    alfa = g2 / den
    wpp = (alfa * F.relu(g)).sum(dim=(2, 3), keepdim=True)
    campp = F.relu((wpp * A).sum(1, keepdim=True))
    tam = (x_norm.shape[2], x_norm.shape[3])
    cam = F.interpolate(cam, size=tam, mode="bilinear", align_corners=False)
    campp = F.interpolate(campp, size=tam, mode="bilinear", align_corners=False)
    return cam[0, 0], campp[0, 0]


def mapa_smoothgrad(objetivo, x_norm, clase, generador, copias=SMOOTHGRAD_COPIAS, sigma_fraccion=SMOOTHGRAD_SIGMA,
                    lote=SMOOTHGRAD_LOTE):
    """SmoothGrad: copias con ruido gaussiano de sigma = fracción × (máximo − mínimo de la imagen normalizada);
    gradiente de la salida explicada respecto de la imagen; promedio de las copias; valor absoluto; suma de
    canales. El ruido sale de un generador en CPU con semilla (reproducible)."""
    sigma = float(sigma_fraccion * (x_norm.max() - x_norm.min()))
    total = torch.zeros_like(x_norm, dtype=torch.float32)
    for ini in range(0, copias, lote):
        n = min(lote, copias - ini)
        ruido = torch.randn((n,) + tuple(x_norm.shape[1:]), generator=generador).to(x_norm.device) * sigma
        xr = (x_norm + ruido).detach().requires_grad_(True)
        y = objetivo.escalar(objetivo.modelo(xr), clase).sum()
        g, = torch.autograd.grad(y, xr)
        total += g.detach().float().sum(0, keepdim=True)
    return (total / copias).abs().sum(1)[0]


def rangos(mapa):
    """Rango de cada píxel (0 = mayor valor). Los empates se resuelven por posición, siempre igual."""
    orden = torch.argsort(mapa.flatten(), descending=True, stable=True)
    r = torch.empty_like(orden)
    r[orden] = torch.arange(orden.numel(), device=orden.device)
    return r.view(mapa.shape)


def dice_y_exhaustividad(r, mascara):
    n_dest = int(round(FRACCION_DESTACADA * r.numel()))
    destacada = r < n_dest
    tp = (destacada & mascara).sum().item()
    lesion = mascara.sum().item()
    return 2 * tp / (n_dest + lesion), tp / lesion


@torch.no_grad()
def curva_perturbacion(objetivo, x_uint8, r, clase, lote=25):
    """Confianza al tapar en negro (antes de normalizar) de a 2% los píxeles de mayor valor (50 pasos)."""
    n_pix = r.numel()
    n_pasos = int(round(1 / PASO_PERTURBACION))
    cortes = [int(round(k * PASO_PERTURBACION * n_pix)) for k in range(1, n_pasos + 1)]
    valores = []
    for ini in range(0, n_pasos, lote):
        tapadas = torch.stack([x_uint8 * (r >= c).unsqueeze(0) for c in cortes[ini:ini + lote]])
        valores.append(objetivo.confianza(objetivo.normalizar(tapadas), clase))
    return torch.cat(valores).float().cpu().numpy()


def aopc(confianza_original, curva):
    """AOPC = promedio de la caída de la salida explicada sobre los 50 pasos (como en la v2)."""
    return float(np.mean(confianza_original - np.asarray(curva)))


def reducir_mapa(mapa, lado=LADO_SPEARMAN):
    return F.adaptive_avg_pool2d(mapa[None, None].float(), lado)[0, 0].cpu().numpy()


def spearman(a, b):
    """Correlación de Spearman entre dos mapas reducidos. Si uno es constante, devuelve NaN."""
    a, b = np.ravel(a), np.ravel(b)
    if np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    return float(stats.spearmanr(a, b).statistic)


# =====================================================================
# Estadística (idéntica a la v2)
# =====================================================================
def bootstrap(funcion, n_elementos, repeticiones=2000, semilla=SEMILLA):
    rng = np.random.default_rng(semilla)
    todos = np.arange(n_elementos)
    puntual = funcion(todos)
    valores = np.array([funcion(rng.integers(0, n_elementos, n_elementos)) for _ in range(repeticiones)])
    return float(puntual), float(np.percentile(valores, 2.5)), float(np.percentile(valores, 97.5))


def wilcoxon(a, b, alternativa="two-sided"):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    d = a[ok] - b[ok]
    if len(d) == 0 or np.all(d == 0):
        return float(np.median(d)) if len(d) else float("nan"), 1.0, int(ok.sum())
    p = stats.wilcoxon(a[ok], b[ok], alternative=alternativa, zero_method="wilcox").pvalue
    return float(np.median(d)), float(p), int(ok.sum())


def holm(valores_p):
    p = np.asarray(valores_p, float)
    m = len(p)
    orden = np.argsort(p)
    ajustados = np.empty(m)
    acumulado = 0.0
    for rango, i in enumerate(orden):
        acumulado = max(acumulado, min(1.0, (m - rango) * p[i]))
        ajustados[i] = acumulado
    return ajustados


# =====================================================================
# Utilidades de los notebooks 10, 11 y 12
# =====================================================================
def semilla_imagen(k):
    """Semilla del ruido de SmoothGrad para la imagen k de TJDR: la misma en todas las redes, modelos y
    decodificaciones (como en la v2)."""
    return SEMILLA * 100000 + int(k)


def mapas_tres_metodos(objetivo, capa, x_norm, clase, k, disp):
    """Mapas (512 × 512, en la GPU) de Grad-CAM, Grad-CAM++ y SmoothGrad para una imagen, con sus segundos.
    Grad-CAM y Grad-CAM++ salen de la misma pasada: el tiempo de esa pasada se asigna a los dos."""
    sincronizar(disp); t0 = time.perf_counter()
    gc, gcpp = mapas_cam(objetivo, capa, x_norm, clase)
    sincronizar(disp); t1 = time.perf_counter()
    sg = mapa_smoothgrad(objetivo, x_norm, clase, torch.Generator().manual_seed(semilla_imagen(k)))
    sincronizar(disp); t2 = time.perf_counter()
    return ({"gradcam": gc, "gradcampp": gcpp, "smoothgrad": sg},
            {"gradcam": t1 - t0, "gradcampp": t1 - t0, "smoothgrad": t2 - t1})


def referencias_dice(pixeles_lesion, n_pixeles=TAMANO * TAMANO, fraccion=FRACCION_DESTACADA):
    """Referencias por imagen con lesión (|A| = 10 % de los píxeles, |B| = píxeles de lesión):
    - al azar (valor esperado de una región A elegida al azar): |A∩B| = fraccion·|B|,
      Dice = 2·fraccion·|B| / (|A| + |B|) y exhaustividad = fraccion;
    - techo (el mejor A posible de ese tamaño): |A∩B| = min(|A|, |B|), Dice = 2·min(|A|,|B|) / (|A| + |B|),
      exhaustividad = min(|A|, |B|) / |B|."""
    b = np.asarray(pixeles_lesion, dtype=float)
    a = float(int(round(fraccion * n_pixeles)))
    return pd.DataFrame({"dice_azar": 2 * fraccion * b / (a + b), "exhaustividad_azar": np.full_like(b, fraccion),
                         "dice_techo": 2 * np.minimum(a, b) / (a + b), "exhaustividad_techo": np.minimum(a, b) / b})


def wilcoxon_con_efecto(a, b):
    """Wilcoxon pareada bilateral de a − b (zero_method='wilcox', como la v2) y tamaño del efecto como
    correlación biserial de rangos pareada: r = (W+ − W−) / (W+ + W−), entre −1 y 1 (Kerby, 2014)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    d = a[ok] - b[ok]
    d_nz = d[d != 0]
    if len(d_nz) == 0:
        return {"n": int(ok.sum()), "mediana_diferencia": float(np.median(d)) if len(d) else float("nan"),
                "p": 1.0, "r_rangos": 0.0}
    p = stats.wilcoxon(a[ok], b[ok], alternative="two-sided", zero_method="wilcox").pvalue
    rangos_ = stats.rankdata(np.abs(d_nz))
    w_mas, w_menos = rangos_[d_nz > 0].sum(), rangos_[d_nz < 0].sum()
    return {"n": int(ok.sum()), "mediana_diferencia": float(np.median(d)), "p": float(p),
            "r_rangos": float((w_mas - w_menos) / (w_mas + w_menos))}


def coma(v, decimales):
    """Número con coma decimal para las tablas LaTeX del artículo (signo menos de LaTeX)."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    s = f"{v:.{decimales}f}".replace(".", "{,}")
    return s.replace("-", "$-$")
