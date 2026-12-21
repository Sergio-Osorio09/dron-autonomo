"""Entorno de entrenamiento del piloto neuronal (fase 3 del plan de IA): miles de X650 a la vez en la GPU.

El simulador de siempre (dron/sim.py) corre a ~4 veces el tiempo real por núcleo: vale para evaluar, no para
aprendizaje por refuerzo. Este es una réplica reducida, en 2D (un corte horizontal a la altura de vuelo), de lo que le
pasa a la red en ese simulador. El árbitro sigue siendo eval/bench.py. Qué copia:

  * MUNDOS: los de dron/world.py (bosque, ciudad, mixto y almacén, todas las densidades), con semillas propias
    (desde SEMILLA0, lejos de las de evaluación). De cada uno, el campo de distancias del corte cada 0,25 m.
  * GUÍA: el punto de mira `LOOK` m por delante en el camino más corto, con el coste por cercanía de planning.astar,
    precalculado para cada celda (0,5 m). En un tercio de los mundos exteriores la guía ignora algunos árboles, como
    cuando el mapa es desconocido.
  * TELÉMETROS: el anillo de 36 rayos (12 m, ruido, lecturas perdidas) y la vista de dron/navrl.py.
  * CONTROL: Collision Prevention (control.collision_prevention, solo con los rayos que más limitan) y la respuesta del
    X650 a la velocidad pedida: un modelo de 5 parámetros ajustado a la física de 4 motores con el autotune
    (escalones al azar de 0-9 m/s; error RMS 0,18 m/s por eje en vuelos no usados para ajustarlo).
  * ERRORES: posición (GPS) y velocidad estimadas, perturbaciones y parámetros del dron al azar.

No copia la altura, el terreno, el despegue ni el aterrizaje.
"""
import math
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dron import tuning  # noqa: E402
from dron.control import cp_accel, cp_reaction  # noqa: E402
from dron.params import PROFILES  # noqa: E402
from dron.world import LENGTH, WIDTH, Box, make_world  # noqa: E402

SEMILLA0 = 10_000_000
RES, CELDA = 0.25, 0.5                # m: campo de distancias y guía
NX, NY = int(LENGTH / RES) + 1, int(WIDTH / RES) + 1
GX, GY = int(LENGTH / CELDA), int(WIDTH / CELDA)
LOOK = float(os.environ.get("DRON_NAVRL_LOOK", 6.0))     # m, el "look" del piloto navrl_x650 (el de NavRL, 4)
METAS = 3                             # metas por mundo
RAYO = 12.0
DT = 0.05                             # s por decisión (telémetros a 20 Hz)
# respuesta del X650 a la velocidad pedida (ver arriba): P, I, aceleración máxima, retardo de actitud y arrastre
RESPUESTA = dict(kp=2.160, ki=0.103, amax=9.52, tau=0.163, drag=0.0423)
TIPOS = [("bosque", d) for d in ("normal", "alta", "extrema", "máxima")] + \
        [("mixto", d) for d in ("normal", "alta", "extrema")] + [("ciudad", d) for d in ("normal", "alta")] + \
        [("almacen", d) for d in ("normal", "alta", "máxima", "máxima")]


def _sdf(obst, X, Y):
    d = np.full(X.shape, 20.0)
    for o in obst:
        if isinstance(o, Box):
            dx = np.maximum(np.maximum(o.x0 - X, X - o.x1), 0)
            dy = np.maximum(np.maximum(o.y0 - Y, Y - o.y1), 0)
            fuera = np.hypot(dx, dy)
            dentro = np.minimum(np.minimum(X - o.x0, o.x1 - X), np.minimum(Y - o.y0, o.y1 - Y))
            d = np.minimum(d, np.where(fuera > 0, fuera, -dentro))
        else:
            d = np.minimum(d, np.hypot(X - o.x, Y - o.y) - o.r)
    return d


def _grafo(libre, coste):
    """Aristas de 8 vecinos entre celdas libres; entrar en n cuesta longitud × coste[n] (como A*)."""
    from scipy.sparse import coo_matrix
    idx = np.arange(GX * GY).reshape(GX, GY)
    I, J, W = [], [], []
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        a = (slice(0, GX - dx), slice(max(0, -dy), GY - max(0, dy)))
        b = (slice(dx, GX), slice(max(0, dy), GY + min(0, dy)))
        ok = libre[a] & libre[b]
        ia, ib, L = idx[a][ok], idx[b][ok], CELDA * math.hypot(dx, dy)
        # traspuesto: se busca desde la meta
        I += [ib, ia]
        J += [ia, ib]
        W += [L * coste[b][ok], L * coste[a][ok]]
    return coo_matrix((np.concatenate(W), (np.concatenate(I), np.concatenate(J))), shape=(GX * GY, GX * GY)).tocsr()


def _cerca(valido):
    """Índice plano de la celda válida más cercana a cada una."""
    from scipy.ndimage import distance_transform_edt
    d, (i, j) = distance_transform_edt(~valido, return_indices=True)
    return (i * GY + j).ravel(), d.ravel() * CELDA


def mundo(args):
    """Un mundo de entrenamiento: campo de distancias, y por meta la distancia que falta y el punto de mira."""
    semilla, tipo = args
    from scipy.sparse.csgraph import dijkstra
    r = random.Random(semilla)
    radio = PROFILES["x650"].radius
    nivel, densidad = tipo
    xs, ys = np.linspace(0, LENGTH, NX), np.linspace(0, WIDTH, NY)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    cx, cy = (np.arange(GX) + 0.5) * CELDA, (np.arange(GY) + 0.5) * CELDA
    CX, CY = np.meshgrid(cx, cy, indexing="ij")
    centros = np.stack([CX.ravel(), CY.ravel()], 1)
    borde = np.minimum(np.minimum(CX, LENGTH - CX), np.minimum(CY, WIDTH - CY))
    for k in range(20):
        w = make_world(nivel, semilla + 104729 * k, density=densidad)
        z = r.uniform(1.8, 4.5)
        obst = [o for o in w.obstacles if o.kind != "techo" and o.top > z]
        clr = np.minimum(_sdf(obst, CX, CY), borde)
        guia = obst
        if nivel != "almacen" and r.random() < 0.33:       # mapa desconocido: la guía no sabe de algunos árboles
            guia = [o for o in obst if isinstance(o, Box) or r.random() > 0.15]
        clr_g = clr if guia is obst else np.minimum(_sdf(guia, CX, CY), borde)
        g_real = _grafo(clr > radio + 0.45, np.ones_like(clr))
        g_guia = _grafo(clr_g > radio + 0.6, 1.0 + 1.5 * np.clip(2.5 - clr_g, 0, 2.5) / 2.5)
        cand = np.nonzero((clr > 1.15).ravel())[0]
        if not len(cand):
            continue
        D, M, metas = [], [], []
        for _ in range(12):
            m = int(cand[r.randrange(len(cand))])
            d = dijkstra(g_real, indices=m)
            if np.mean(np.isfinite(d[cand])) < 0.5:        # meta encerrada
                continue
            _, pred = dijkstra(g_guia, indices=m, return_predecessors=True)
            ok = (pred >= 0) | (np.arange(GX * GY) == m)
            if ok.sum() < 0.3 * (clr > 1.15).sum():
                continue
            pred = np.where(pred < 0, np.arange(GX * GY), pred)
            cur = np.arange(GX * GY)                       # avanzar por el camino hasta alejarse LOOK metros
            for _ in range(24):
                sigue = np.hypot(*(centros[cur] - centros).T) < LOOK
                cur = np.where(sigue, pred[cur], cur)
            c, _ = _cerca(ok.reshape(GX, GY))
            M.append(centros[cur[c]])
            fin = np.isfinite(d)
            c, extra = _cerca(fin.reshape(GX, GY))
            D.append(d[c] + extra)
            metas.append(centros[m])
            if len(metas) == METAS:
                break
        if len(metas) == METAS:
            return (_sdf(obst, X, Y).astype(np.float16), np.array(D, np.float16), np.array(M, np.float16),
                    np.array(metas, np.float32))
    return None


def generar(n, semilla0=SEMILLA0, tipos=TIPOS, jobs=12):
    """n mundos (en paralelo), con los tipos repartidos por igual."""
    with ProcessPoolExecutor(jobs) as ex:
        out = list(ex.map(mundo, [(semilla0 + i, tipos[i % len(tipos)]) for i in range(n)], chunksize=4))
    tipo = np.array([i % len(tipos) for i, o in enumerate(out) if o is not None])
    out = [o for o in out if o is not None]
    return {"sdf": np.stack([o[0] for o in out]), "D": np.stack([o[1] for o in out]),
            "mira": np.stack([o[2] for o in out]), "meta": np.stack([o[3] for o in out]), "tipo": tipo}


class Entorno:
    """N drones, cada uno en un mundo y con una meta al azar. Todo en tensores (PyTorch)."""

    def __init__(self, mundos, n, dev="cuda", escala=3.0, semilla=0, azar=1.0, c_tiempo=0.10):
        import torch
        self.t, self.n, self.dev, self.e, self.azar = torch, n, dev, escala, azar
        self.c_tiempo = c_tiempo
        self.g = torch.Generator(device=dev).manual_seed(semilla)
        T = lambda x, d=None: torch.as_tensor(x, device=dev, dtype=d)
        self.sdf_, self.D_ = T(mundos["sdf"]).reshape(-1), T(mundos["D"]).reshape(-1)
        self.mira_, self.meta_ = T(mundos["mira"]).reshape(-1, 2), T(mundos["meta"]).reshape(-1, 2)
        self.tipo_ = T(mundos["tipo"])
        self.M = len(mundos["tipo"])
        prof = PROFILES["x650"]
        P = tuning.params("x650")
        self.radio, self.acc = prof.radius, cp_accel(prof, P)
        self.react, self.base = cp_reaction(prof, P), prof.radius + P["cp_margin"]
        self.a_mis = min(prof.acc_hor * P["m_acc"], prof.acc_max)          # mission.a_mis
        self.acc_hor, self.acc_valla = prof.acc_hor, tuning.FACTORY["cp_acc"] * prof.acc_hor
        self.v_max = min(P["cruise"] * prof.v_cruise, 0.9 * prof.v_max)
        self.lim = T([LENGTH, WIDTH], torch.float32)
        self.ang = torch.arange(36, device=dev) * (math.pi / 18)
        self.frente = torch.arange(-4, 5, device=dev) * math.radians(9)     # cámara de profundidad, ±36°
        z = lambda *s: torch.zeros(*s, device=dev)
        self.p, self.v, self.a, self.I, self.b, self.dist_ext = (z(n, 2) for _ in range(6))
        self.fase, self.k, self.paso, self.margen, self.D0 = z(n), z(n, 4), z(n), z(n), z(n)
        self.w, self.m = z(n).long(), z(n).long()
        self.prev = z(n, 2)
        self.reiniciar(torch.ones(n, dtype=torch.bool, device=dev))

    def u(self, *s):
        return self.t.rand(*s, generator=self.g, device=self.dev)

    def nn(self, *s):
        return self.t.randn(*s, generator=self.g, device=self.dev)

    # ---- consultas al mundo
    def sdf(self, w, p):
        """Campo de distancias bilineal en p (…, 2) del mundo w (…)."""
        t = self.t
        x = (p[..., 0] / RES).clamp(0, NX - 1.001)
        y = (p[..., 1] / RES).clamp(0, NY - 1.001)
        i, j = x.long(), y.long()
        fx, fy = x - i, y - j
        k = (w * NX + i) * NY + j
        s = self.sdf_
        return t.lerp(t.lerp(s[k].float(), s[k + NY].float(), fx), t.lerp(s[k + 1].float(), s[k + NY + 1].float(), fx), fy)

    def celda(self, p):
        i = (p[..., 0] / CELDA).long().clamp(0, GX - 1)
        j = (p[..., 1] / CELDA).long().clamp(0, GY - 1)
        return (self.w * METAS + self.m) * (GX * GY) + i * GY + j

    def falta(self, p, w=None, m=None):
        """Metros que faltan por el camino más corto (bilineal entre celdas)."""
        t = self.t
        x = (p[..., 0] / CELDA - 0.5).clamp(0, GX - 1.001)
        y = (p[..., 1] / CELDA - 0.5).clamp(0, GY - 1.001)
        i, j = x.long(), y.long()
        w, m = (self.w, self.m) if w is None else (w, m)
        k = (w * METAS + m) * (GX * GY) + i * GY + j
        d = self.D_
        return t.lerp(t.lerp(d[k].float(), d[k + GY].float(), x - i),
                      t.lerp(d[k + 1].float(), d[k + GY + 1].float(), x - i), y - j)

    def rayos(self, ang):
        """Distancia (N, R) desde cada dron en las direcciones ang (N, R): avance por esferas sobre el campo."""
        t = self.t
        d = t.stack([ang.cos(), ang.sin()], -1)
        w = self.w[:, None].expand(ang.shape)
        s = t.zeros_like(ang)
        for _ in range(18):
            h = self.sdf(w, self.p[:, None] + d * s[..., None])
            s = (s + t.where(h < 0.02, t.zeros_like(h), h)).clamp(max=RAYO)
        return s

    # ---- episodios
    def reiniciar(self, q):
        t = self.t
        idx = q.nonzero()[:, 0]
        if not len(idx):
            return
        # salida libre, a 15-95 m de la meta por el camino: 24 candidatas por dron y se queda la primera que vale
        n, C = len(idx), 24
        w = t.randint(self.M, (n, C), generator=self.g, device=self.dev)
        m = t.randint(METAS, (n, C), generator=self.g, device=self.dev)
        p = 1.5 + self.u(n, C, 2) * (self.lim - 3.0)
        d = self.falta(p, w, m)
        vale = (self.sdf(w, p) > 1.2) & (d > 15) & (d < 95)
        k = vale.float().argmax(1, keepdim=True)
        self.w[idx], self.m[idx] = w.gather(1, k)[:, 0], m.gather(1, k)[:, 0]
        self.p[idx] = p.gather(1, k[..., None].expand(-1, 1, 2))[:, 0]
        self.D0[idx] = d.gather(1, k)[:, 0]
        self.v[idx] = 0
        self.a[idx] = 0
        self.I[idx] = 0
        self.prev[idx] = 0
        self.paso[idx] = 0
        self.b[idx] = self.azar * (0.1 + 0.8 * self.u(n, 1)) * self.nn(n, 2)   # GPS ~0,3 m; VIO, hasta 1-1,7
        self.fase[idx] = self.u(n) * math.pi / 18
        self.k[idx] = 1 + self.azar * 0.15 * (2 * self.u(n, 4) - 1)
        self.margen[idx] = 0.7 + 0.9 * self.u(n)

    def observar(self):
        """(rayos (N, 1, 36, 4), estado (N, 8)) como dron/navrl.py, y guarda las lecturas para Collision Prevention."""
        t = self.t
        self.pe = self.p + self.b
        self.ve = self.v + 0.1 * self.azar * self.nn(self.n, 2)
        meta = self.meta_[self.w * METAS + self.m]
        self.dm = (meta - self.pe).norm(dim=-1)
        mira = self.mira_[self.celda(self.pe)].float()
        mira = t.where((self.dm < LOOK)[:, None], meta, mira)
        d = mira - self.pe
        dist = d.norm(dim=-1)
        cerca = dist < 0.3                        # como mission._reactive: demasiado cerca, a la meta
        d = t.where(cerca[:, None], meta - self.pe, d)
        dist = t.where(cerca, self.dm, dist).clamp(min=1e-3)
        self.gx = d / dist[:, None]
        self.gy = t.stack([-self.gx[:, 1], self.gx[:, 0]], -1)
        # anillo: girado `fase` respecto a la dirección de la meta (el del dron va con su rumbo)
        a0 = t.atan2(self.gx[:, 1], self.gx[:, 0])[:, None]
        ang = a0 + self.ang - self.fase[:, None]
        va = t.atan2(self.ve[:, 1], self.ve[:, 0])[:, None] + self.frente
        self.rang = t.cat([ang, va], 1)
        r = self.rayos(self.rang)
        self.real = r
        eco = r < RAYO - 1e-3
        r = t.where(eco, (r + self.azar * self.nn(r.shape) * (0.02 * r + 0.02)).clamp(0, RAYO), r)
        r = t.where(self.u(*r.shape) < 0.02 * self.azar, t.full_like(r, RAYO), r)
        self.lect = r
        anillo = r[:, :36]
        v = t.minimum(anillo, anillo.roll(-1, 1))             # el más cercano de los dos vecinos
        # la geovalla, desde la posición estimada
        phi = a0 + self.ang
        for k, c in ((0, phi.cos()), (1, phi.sin())):
            x = self.pe[:, k:k + 1]
            b = t.where(c > 0, self.lim[k] - x, x) - self.margen[:, None]
            v = t.minimum(v, b / c.abs().clamp(min=1e-6))
        v = (v.clamp(min=0) / self.e).clamp(max=4.0)
        l = (4.0 - v.clamp(min=0.1))
        lidar = t.stack([t.zeros_like(l), l, l, l], -1)[:, None]
        z, o = t.zeros(self.n, device=self.dev), t.ones(self.n, device=self.dev)
        est = t.stack([o, z, z, dist / self.e, z, (self.ve * self.gx).sum(-1) / self.e,
                       (self.ve * self.gy).sum(-1) / self.e, z], -1)
        return lidar, est

    def privilegiado(self):
        """Lo que ve solo el crítico: lo que falta de verdad, la holgura y la aceleración."""
        t = self.t
        return t.stack([self.falta(self.p) / 30, self.sdf(self.w, self.p).clamp(max=4) / 2, self.dm / 30,
                        (self.a * self.gx).sum(-1) / 5, (self.a * self.gy).sum(-1) / 5], -1)

    def _cp(self, v_sp):
        """Collision Prevention (control.collision_prevention) con los rayos que más limitan."""
        t = self.t
        ve = self.v
        vel = ve.norm(dim=-1)
        tope = t.sqrt(2 * self.acc * (self.lect.max(1)[0] - self.base - self.react * vel).clamp(min=0.5))
        v = v_sp * (tope / v_sp.norm(dim=-1).clamp(min=1e-6)).clamp(max=1)[:, None]
        n = self.n
        dx, dy = self.rang.cos(), self.rang.sin()
        u = t.stack([dx, dy], -1)
        val = t.tensor([[1., 0], [-1, 0], [0, 1], [0, -1]], device=self.dev).expand(n, 4, 2)
        dv = t.stack([self.lim[0] - self.pe[:, 0], self.pe[:, 0], self.lim[1] - self.pe[:, 1], self.pe[:, 1]], -1)
        cierre = (u * ve[:, None]).sum(-1)
        cv = (val * ve[:, None]).sum(-1)
        sitio = self.lect - self.base - self.react * cierre.clamp(min=0)
        sitio = t.where(self.lect >= RAYO - 1e-3, t.full_like(sitio, 50.0), sitio)
        sv = dv - (self.radio + 1.0) - 0.15 * cv.clamp(min=0)
        u, sitio, cierre = t.cat([u, val], 1), t.cat([sitio, sv], 1), t.cat([cierre, cv], 1)
        acc = t.full_like(sitio, self.acc)
        acc[:, -4:] = self.acc_valla
        l1 = t.sqrt(2 * acc * sitio.clamp(min=0))
        l0 = t.where(sitio < 0, -(-3 * sitio).clamp(max=1.5), l1)
        peor = (l0 - (u * v[:, None]).sum(-1)).topk(10, dim=1, largest=False)[1]
        g = lambda x: x.gather(1, peor)
        ux = u.gather(1, peor[..., None].expand(-1, -1, 2))
        l0, l1, sitio, cierre = g(l0), g(l1), g(sitio), g(cierre)
        for lim in (l0, l1):
            for k in range(10):
                q = ux[:, k]
                v = v - ((v * q).sum(-1) - lim[:, k]).clamp(min=0)[:, None] * q
        falta = ((cierre ** 2 - l1 ** 2) / (2 * sitio.clamp(min=0.3))).clamp(0, self.acc_hor)
        falta = t.where(cierre > l1 + 0.3, falta, t.zeros_like(falta))
        k = falta.max(1)
        ff = -k[0][:, None] * ux.gather(1, k[1][:, None, None].expand(-1, 1, 2))[:, 0]
        return v, ff

    def avanzar(self, acc_red):
        """acc_red (N, 2): velocidad pedida por la red en el marco de la meta, en sus unidades. Devuelve (recompensa,
        fin, info)."""
        t = self.t
        v_sp = (acc_red[:, :1] * self.gx + acc_red[:, 1:2] * self.gy) * self.e
        tope = t.sqrt(2 * 0.7 * self.a_mis * self.dm).clamp(max=self.v_max)      # mission._reactive
        n = v_sp.norm(dim=-1).clamp(min=1e-6)
        v_sp = v_sp * (tope / n).clamp(max=1)[:, None]
        R = RESPUESTA
        kp, tau, amax, drag = R["kp"] * self.k[:, :1], R["tau"] * self.k[:, 1:2], R["amax"] * self.k[:, 2:3], \
            R["drag"] * self.k[:, 3:4]
        self.dist_ext = 0.95 * self.dist_ext + 0.31 * 0.4 * self.azar * self.nn(self.n, 2)
        d0 = self.falta(self.p)
        holg = t.full((self.n,), 9.0, device=self.dev)
        h = 0.0125
        for s in range(4):
            if s % 2 == 0:
                vc, ff = self._cp(v_sp)
            e = vc - self.v
            c = kp * e + R["ki"] * self.I + ff + drag * vc.norm(dim=-1, keepdim=True) * vc
            nc = c.norm(dim=-1, keepdim=True)
            sat = nc > amax
            c = t.where(sat, c * amax / nc.clamp(min=1e-6), c)
            self.I = t.where(sat, self.I, self.I + e * h)
            self.a = self.a + (c - self.a) * (h / tau).clamp(max=1)
            self.v = self.v + (self.a - drag * self.v.norm(dim=-1, keepdim=True) * self.v + self.dist_ext) * h
            self.p = self.p + self.v * h
            holg = t.minimum(holg, self.sdf(self.w, self.p))
        borde = t.minimum(self.p, self.lim - self.p).min(-1)[0]
        holg = t.minimum(holg, borde)
        self.paso += 1
        self.b = self.b + 0.01 * self.azar * self.nn(self.n, 2)
        self.fase = (self.fase + 0.02 * self.nn(self.n)).clamp(0, math.pi / 18)
        meta = self.meta_[self.w * METAS + self.m]
        choque = holg < self.radio
        llega = ((meta - self.p - self.b).norm(dim=-1) < 1.0) & ~choque
        agotado = (self.paso * DT > 60.0) & ~choque & ~llega
        avance = (d0 - self.falta(self.p)).clamp(-1, 1)
        roce = ((self.radio + 0.35 - holg) / 0.35).clamp(0, 1)
        dif = acc_red - self.prev
        self.prev = acc_red.clone()
        r = avance - self.c_tiempo - 0.3 * roce - 0.02 * (dif ** 2).sum(-1) - 100.0 * choque + 10.0 * llega - 20.0 * agotado
        fin = choque | llega | agotado
        info = {"choque": choque, "llega": llega, "agotado": agotado, "tiempo": self.paso * DT, "D0": self.D0.clone(),
                "tipo": self.tipo_[self.w].clone()}
        return r, fin, info
