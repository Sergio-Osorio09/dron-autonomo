"""Localización respecto al mapa en interior: corrige la DERIVA de la odometría visual-inercial (VIO).

En el almacén no hay GPS y el VIO se va ~1 % de lo recorrido: al llegar al fondo, 0,8-1,3 m. En pasillos de 2,4 m el dron
creía estar sobre la plataforma y estaba sobre una estantería, y agotaba el tiempo sin poder bajar.

Como los robots de almacén (la corrección map→odom de AMCL en ROS): el VIO da el movimiento, suave y rápido, y los ecos
de los telémetros y de la cámara de profundidad se encajan con el MAPA para saber cuánto se ha ido.

  * Estado: deriva del VIO en x, y, z y error de rumbo, con su covarianza. Entre barridos crece con lo recorrido.
  * Medida: con la posición y el rumbo buenos, cada eco cae sobre una superficie del mapa. El residuo es su distancia
    (con signo) a la superficie más cercana, y su gradiente dice hacia dónde moverse: Gauss-Newton sobre el campo de
    distancias, como Hector SLAM (Kohlbrecher et al., 2011) con el ajuste escrito como un filtro de Kalman iterado.
    En un pasillo largo, los ecos no dicen nada a lo largo de él: ahí la covarianza no baja y manda el VIO.
  * Lo que no está en el mapa o cae en la superficie equivocada pesa poco (Geman-McClure); con pocos ecos que encajen,
    el barrido no se usa.

Usa el estado ESTIMADO y el mapa que ya usa el planificador; nunca la posición real.
"""
import math

import numpy as np

STEP_MIN = 0.05            # m: por debajo de esto no hay nada que propagar
Q_POS, Q_YAW = 0.03, 0.003  # deriva que se espera por √m recorrido (m y rad): 3 cm en 1 m, 16 cm en 30 m sin ecos útiles
S0_POS, S0_YAW = 0.05, math.radians(2.0)   # incertidumbre al despegar (sale de un sitio conocido)
S_ECO, K_ECO = 0.05, 0.02  # m y fracción: ruido de un eco (2 % + 2 cm) más el error del propio mapa
CORREL = 6.0               # los ecos de un barrido no son independientes (misma pose, misma pared): pesan 1/6
MIN_ECOS, MIN_ENCAJAN = 4, 0.5    # con pocos ecos (por encima de las estanterías) la covarianza ya dice que informan poco
MAX_DEPTH = 110            # píxeles de profundidad por barrido (submuestreados: más no cambia el ajuste)


class KnownMap:
    """Distancia con signo (y gradiente) a la superficie más cercana del mapa conocido: cajas, pilares y suelo."""

    def __init__(self, world):
        self.cyl, self.box = world._arrays()

    def query(self, P):
        n = len(P)
        best, G = P[:, 2].copy(), np.tile([0.0, 0.0, 1.0], (n, 1))       # el suelo (llano en interior)
        rows = np.arange(n)
        if len(self.box):
            lo, hi = self.box[:, [0, 2, 4]], self.box[:, [1, 3, 5]]
            a, b = lo[None] - P[:, None], P[:, None] - hi[None]           # > 0: fuera por ese lado
            out = np.maximum(np.maximum(a, b), 0.0)
            d = np.sqrt((out ** 2).sum(-1))
            face = np.maximum(a, b)                                       # dentro: la cara más cercana (negativa)
            d = np.where(d > 0, d, face.max(-1))
            k = np.abs(d).argmin(1)
            db, ab, bb, ob, fb = d[rows, k], a[rows, k], b[rows, k], out[rows, k], face[rows, k]
            sign = np.where(ab > bb, -1.0, 1.0)
            g = np.where(db[:, None] > 0, ob * sign / np.maximum(db, 1e-9)[:, None], 0.0)
            ins = db <= 0
            if ins.any():
                ax = fb[ins].argmax(1)
                g[ins] = 0.0
                g[np.flatnonzero(ins), ax] = sign[ins, ax]
            m = np.abs(db) < np.abs(best)
            best, G = np.where(m, db, best), np.where(m[:, None], g, G)
        if len(self.cyl):
            dx, dy = P[:, None, 0] - self.cyl[None, :, 0], P[:, None, 1] - self.cyl[None, :, 1]
            r = np.hypot(dx, dy)
            d = r - self.cyl[None, :, 2]                                  # pilares hasta el techo: solo su pared
            k = np.abs(d).argmin(1)
            db, rb = d[rows, k], np.maximum(r[rows, k], 1e-9)
            g = np.stack([dx[rows, k] / rb, dy[rows, k] / rb, np.zeros(n)], 1)
            m = np.abs(db) < np.abs(best)
            best, G = np.where(m, db, best), np.where(m[:, None], g, G)
        return best, G


class MapLocalizer:
    def __init__(self, mapa):
        self.map = mapa
        self.b = np.zeros(4)                       # deriva del VIO (x, y, z) y error de rumbo
        self.P = np.diag([S0_POS ** 2] * 3 + [S0_YAW ** 2])
        self.last = None
        self.used = self.skipped = 0

    def correct(self, vio_pos):
        """Posición del VIO sin la deriva estimada."""
        return vio_pos - self.b[:3]

    def moved(self, p):
        """Lo recorrido desde la última vez aumenta la incertidumbre de la deriva."""
        if self.last is None:
            self.last = p.copy()
        ds = float(np.linalg.norm(p - self.last))
        if ds > STEP_MIN:
            self.last = p.copy()
            self.P += np.diag([Q_POS ** 2 * ds] * 3 + [Q_YAW ** 2 * ds])

    def scan(self, p, dirs, dists, rmax):
        """Encaja un barrido visto desde la posición estimada `p` (ya corregida). Devuelve lo que hay que mover `p`
        (x, y, z), o None si el barrido no sirve."""
        D, d = np.asarray(dirs, float), np.asarray(dists, float)
        ok = np.isfinite(d) & (d < rmax - 1e-3) & (d > 0.15)
        D, d = D[ok], d[ok]
        if len(d) < MIN_ECOS:
            self.skipped += 1
            return None
        s2 = (S_ECO + K_ECO * d) ** 2
        R = D * d[:, None]                         # ecos relativos al dron
        Pi = np.linalg.inv(self.P)
        x = np.zeros(4)                            # corrección: posición y rumbo
        # hasta qué residuo es creíble un eco: el ruido más lo que puede haberse ido la posición
        c2 = 9.0 * (s2 + max(self.P[0, 0], self.P[1, 1], self.P[2, 2]) + self.P[3, 3] * d ** 2)
        yaw0 = self.b[3]
        for _ in range(3):
            c, s = math.cos(-(yaw0 + x[3])), math.sin(-(yaw0 + x[3]))
            Q = np.stack([c * R[:, 0] - s * R[:, 1], s * R[:, 0] + c * R[:, 1], R[:, 2]], 1)
            r, G = self.map.query(p + x[:3] + Q)
            J = np.column_stack([G, G[:, 0] * Q[:, 1] - G[:, 1] * Q[:, 0]])     # d(eco)/d(rumbo) = −ẑ × Q
            w = (c2 / (c2 + r * r)) ** 2 / (s2 * CORREL)
            A = J.T @ (J * w[:, None]) + Pi
            dx = -np.linalg.solve(A, J.T @ (w * r) + Pi @ x)
            x += dx
            if np.abs(dx).max() < 1e-3:
                break
        if (r * r < c2).mean() < MIN_ENCAJAN:      # no se parece al mapa: mejor no tocar nada
            self.skipped += 1
            return None
        self.P = np.linalg.inv(A)
        self.b[:3] -= x[:3]
        self.b[3] += x[3]
        self.used += 1
        return x[:3]
