"""Piloto NEURONAL NavRL: una red ya entrenada que decide la velocidad a pedir entre obstáculos (fase 2 del plan de IA).

NavRL (Xu, Han, Shen, Jin y Shimada, Carnegie Mellon; "NavRL: Learning Safe Flight in Dynamic Environments", IEEE
RA-L 2025, arXiv 2409.15634; github.com/Zhefan-Xu/NavRL, licencia MIT en `modelos/LICENSE_navrl`) se entrenó con PPO
en Isaac Sim (OmniDrones). Pesos: `modelos/navrl.pt`, copiados de `quick-demos/ckpts/navrl_checkpoint.pt` (commit
3725bcc). Es la misma red, reescrita sin torchrl; `externos/navrl_original.py` comprueba que da la
misma respuesta que el código original (diferencia máxima 6e-7 m/s), y aquí corre en numpy (pesos en `modelos/navrl.npz`).

Qué ve (en el marco de la dirección a la meta: x hacia la meta, y a su izquierda):
  * 36 rayos horizontales cada 10°, empezando en la dirección a la meta y girando a la izquierda, de 4 m de alcance,
    como (4 − distancia), en 4 columnas de elevación (−10°, 0°, 10°, 20°): la primera vacía, las otras 3 iguales
    (así lo hace su demo 2D);
  * su estado: dirección a la meta (unitaria), distancia horizontal, distancia vertical (0) y su velocidad;
  * hasta 5 obstáculos móviles (aquí ninguno: los telémetros no distinguen qué se mueve).
Qué responde: la velocidad a pedir, como mucho 2 m/s por eje (la media de una distribución Beta).

Nuestro anillo de telémetros ya tiene 36 rayos cada 10° (sensors.RING), pero orientados con el dron: se remuestrean en
la dirección de la meta tomando el más cercano de los dos vecinos. Los bordes de la arena (la geovalla), que los
telémetros no ven, entran como obstáculos.

`escala` (> 1) es un experimento: se le muestra el mundo encogido `escala` veces (distancias y velocidades divididas) y
su respuesta se multiplica. Ve `4·escala` m y vuela hasta `2·escala` m/s, pero ve los huecos `escala` veces más
estrechos de lo que son. La red se entrenó a 2 m/s; esto no la hace saber volar más rápido.
"""
import math
import os

import numpy as np

ALCANCE = 4.0        # m, alcance de los rayos con que se entrenó (MAX_RAY_LENGTH)
V_MAX = 2.0          # m/s, límite de la acción (ActorConfig.action_limit)
PESOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modelos", "navrl.npz")
PESOS_PT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modelos", "navrl.pt")

# Corre en numpy: la red es pequeña (177.000 parámetros, ~0,4 ms por decisión) y así el simulador no necesita PyTorch.
# (Con PyTorch, cada proceso del banco de pruebas cargaba ~2 GB de CUDA: con 12 procesos se agotaba la memoria virtual
# de Windows y fallaba al cargar sus DLL.) Los pesos salen de navrl.pt con `python -m dron.navrl` (necesita PyTorch).

_PASO = math.radians(10)
_W = {}            # pesos ya cargados, por archivo


def convertir():
    """navrl.pt (PyTorch, el original) → navrl.npz (numpy), con los nombres de capa de esta reescritura."""
    import torch
    sd = torch.load(PESOS_PT, map_location="cpu", weights_only=True)
    f, a = "feature_extractor.module.", "actor.module.0.module."
    nombres = {"c0": f + "0.module.0", "c1": f + "0.module.2", "c2": f + "0.module.4", "l": f + "0.module.7",
               "ln": f + "0.module.8", "d0": f + "1.module.1.0", "dn0": f + "1.module.1.2", "d1": f + "1.module.1.3",
               "dn1": f + "1.module.1.5", "t0": f + "3.module.0", "tn0": f + "3.module.2", "t1": f + "3.module.3",
               "tn1": f + "3.module.5", "alfa": a + "alpha_layer", "beta": a + "beta_layer"}
    w = {}
    for k, n in nombres.items():
        w[k + "_w"] = sd[n + ".weight"].numpy()
        w[k + "_b"] = sd[n + ".bias"].numpy()
    np.savez(PESOS, **w)


def pesos(archivo="navrl.npz"):
    """Pesos de una red: un archivo de `modelos/` o una ruta. Los reentrenados (eval/entrena_navrl.py) llevan dentro
    su `escala` y su `vmax` (límite de la acción por eje, en unidades de la red)."""
    if archivo not in _W:
        ruta = archivo if os.path.exists(archivo) else os.path.join(os.path.dirname(PESOS), archivo)
        with np.load(ruta) as z:
            _W[archivo] = {k: z[k].astype(np.float64) for k in z.files}
    return _W[archivo]


def _conv(x, w, b, stride, pad):
    """Conv2d de PyTorch (correlación cruzada) sobre x (C, H, W)."""
    x = np.pad(x, ((0, 0), (pad[0], pad[0]), (pad[1], pad[1])))
    o, _, kh, kw = w.shape
    ho = (x.shape[1] - kh) // stride[0] + 1
    wo = (x.shape[2] - kw) // stride[1] + 1
    y = np.zeros((o, ho, wo))
    for i in range(kh):
        for j in range(kw):
            parche = x[:, i:i + stride[0] * (ho - 1) + 1:stride[0], j:j + stride[1] * (wo - 1) + 1:stride[1]]
            y += np.einsum("oc,chw->ohw", w[:, :, i, j], parche)
    return y + b[:, None, None]


def _elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))


def _lrelu(x):
    return np.where(x > 0, x, 0.01 * x)


def _ln(x, g, b):
    return (x - x.mean()) / np.sqrt(x.var() + 1e-5) * g + b


def accion(lidar, estado, dyn=None, archivo="navrl.npz"):
    """La red: rayos (36, 4), estado (8,), obstáculos móviles (5, 10) → velocidad en el marco de la meta (3,), ±2 m/s.
    Media de la distribución Beta (lo que usa NavRL al volar: ExplorationType.MEAN)."""
    W = pesos(archivo)
    vmax = float(W.get("vmax", V_MAX))
    x = np.asarray(lidar, float)[None]
    x = _elu(_conv(x, W["c0_w"], W["c0_b"], (1, 1), (2, 1)))
    x = _elu(_conv(x, W["c1_w"], W["c1_b"], (2, 1), (2, 1)))
    x = _elu(_conv(x, W["c2_w"], W["c2_b"], (2, 2), (2, 1)))
    cnn = _ln(W["l_w"] @ x.reshape(-1) + W["l_b"], W["ln_w"], W["ln_b"])
    d = np.zeros(50) if dyn is None else np.asarray(dyn, float).reshape(-1)
    d = _ln(_lrelu(W["d0_w"] @ d + W["d0_b"]), W["dn0_w"], W["dn0_b"])
    d = _ln(_lrelu(W["d1_w"] @ d + W["d1_b"]), W["dn1_w"], W["dn1_b"])
    # CatTensors de torchrl ORDENA las claves: el orden real es rayos, obstáculos móviles, estado (no el que se lee
    # en su ppo.py; con ese, la red solo llegaba a la meta en 2 de 20 vuelos de su propia demo)
    f = np.concatenate([cnn, d, np.asarray(estado, float)])
    f = _ln(_lrelu(W["t0_w"] @ f + W["t0_b"]), W["tn0_w"], W["tn0_b"])
    f = _ln(_lrelu(W["t1_w"] @ f + W["t1_b"]), W["tn1_w"], W["tn1_b"])
    a = 1 + np.logaddexp(0, W["alfa_w"] @ f + W["alfa_b"])
    b = 1 + np.logaddexp(0, W["beta_w"] @ f + W["beta_b"])
    return 2 * vmax * a / (a + b) - vmax


def vista(p, rays, u, escala=1.0, arena=None, margen=0.0, sectores=()):
    """Matriz 36×4 de rayos que espera la red, desde la posición estimada `p`, con la dirección a la meta `u`.
    `rays`: lecturas de los telémetros (sensors.read); `arena`: (largo, ancho) para meter la geovalla; `sectores`:
    lo que ve la cámara de profundidad alrededor de la altura del dron (sensors.depth_sectors): la copa de un arbusto
    justo por debajo del plano de los telémetros."""
    horiz = [r for r in rays if abs(r["dir"][2]) < 1e-6]
    ang = np.array([math.atan2(r["dir"][1], r["dir"][0]) for r in horiz])
    dist = np.array([float(r["dist"]) for r in horiz])
    a0 = math.atan2(u[1], u[0])
    rango = np.full((36, 4), ALCANCE)
    for h in range(36):
        phi = a0 + math.radians(10 * h)
        if len(horiz):
            dif = np.abs((ang - phi + math.pi) % (2 * math.pi) - math.pi)
            vec = np.argsort(dif)[:2]
            d = float(dist[vec].min())
        else:
            d = math.inf
        for r in sectores:
            if abs((math.atan2(r["dir"][1], r["dir"][0]) - phi + math.pi) % (2 * math.pi) - math.pi) < _PASO:
                d = min(d, float(r["dist"]))
        if arena is not None:                         # la geovalla: distancia al borde en esta dirección
            c, s = math.cos(phi), math.sin(phi)
            for comp, pos, lim in ((c, p[0], arena[0]), (s, p[1], arena[1])):
                if comp > 1e-6:
                    d = min(d, (lim - pos - margen) / comp)
                elif comp < -1e-6:
                    d = min(d, (pos - margen) / -comp)
        rango[h, 1:4] = min(max(d, 0.0) / escala, ALCANCE)
    return ALCANCE - np.maximum(rango, 0.1)


def velocidad(p, v, meta, rays, escala=1.0, arena=None, margen=0.0, archivo="navrl.npz", sectores=()):
    """Velocidad horizontal (vx, vy) que pide NavRL para ir de `p` (con velocidad `v`) hacia `meta`."""
    d = np.array([meta[0] - p[0], meta[1] - p[1]], float)
    dist = float(np.linalg.norm(d))
    if dist < 1e-6:
        return np.zeros(2)
    escala = float(pesos(archivo).get("escala", escala))
    gx = d / dist
    gy = np.array([-gx[1], gx[0]])                    # z × x: a la izquierda de la meta
    vv = np.asarray(v[:2], float) / escala
    estado = [1.0, 0.0, 0.0, dist / escala, 0.0, float(vv @ gx), float(vv @ gy), 0.0]
    lidar = vista(p, rays, gx, escala, arena, margen, sectores)
    a = accion(lidar, estado, archivo=archivo)
    return (a[0] * gx + a[1] * gy) * escala


if __name__ == "__main__":
    convertir()
    print("pesos guardados en", PESOS)
