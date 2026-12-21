"""Reentrena el piloto neuronal (dron/navrl.py) para el X650 con PPO en eval/entorno_navrl.py (GPU, PyTorch).

Parte de los pesos de NavRL con escala 3 (ve 12 m, el alcance de nuestros telémetros). El actor es la misma red, así
que el resultado se vuela con dron/navrl.py; el crítico es nuevo y ve además lo que solo sabe el simulador (lo que
falta de verdad, la holgura). PPO: Schulman et al. 2017; GAE; crítico asimétrico: Pinto et al. 2017.

    # la receta de dron/modelos/navrl_x650.npz (~25 min en una RTX 4060): 24 M decisiones con la mira a 4 m y 39 M a 6 m
    DRON_NAVRL_LOOK=4 python eval/entrena_navrl.py --mundos m4.npz --generar 2048          # genera los mundos (~40 s)
    DRON_NAVRL_LOOK=4 python eval/entrena_navrl.py --mundos v4.npz --generar 104 --semilla0 20000000
    DRON_NAVRL_LOOK=4 python eval/entrena_navrl.py --mundos m4.npz --val v4.npz --pasos 120 --cada 40 --out a.npz
    python eval/entrena_navrl.py --mundos m6.npz --generar 2048
    python eval/entrena_navrl.py --mundos v6.npz --generar 104 --semilla0 20000000
    python eval/entrena_navrl.py --mundos m6.npz --val v6.npz --pasos 200 --cada 40 --tiempo 0.25 --inicio a.npz --out b.npz
    python eval/entrena_navrl.py --mundos v6.npz --probar b.npz                                 # solo evaluar (en 2D)
    DRON_NAVRL_PESOS=b.npz DRON_NAVRL_LOOK=6 python eval/bench.py --n 60 pilot=navrl            # volarla

El árbitro es eval/bench.py, no la evaluación en 2D.
"""
import argparse
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import entorno_navrl as E  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def mlp(*d):
    c = []
    for a, b in zip(d[:-1], d[1:]):
        c += [nn.Linear(a, b), nn.LeakyReLU(), nn.LayerNorm(b)]
    return c


class Actor(nn.Module):
    """La red de NavRL con los nombres de capa de dron/navrl.py (c0_w, l_b...)."""

    def __init__(self, vmax):
        super().__init__()
        self.vmax = vmax
        c = dict(c0=nn.Conv2d(1, 4, (5, 3), padding=(2, 1)), c1=nn.Conv2d(4, 16, (5, 3), (2, 1), (2, 1)),
                 c2=nn.Conv2d(16, 16, (5, 3), (2, 2), (2, 1)), l=nn.Linear(288, 128), ln=nn.LayerNorm(128),
                 d0=nn.Linear(50, 128), dn0=nn.LayerNorm(128), d1=nn.Linear(128, 64), dn1=nn.LayerNorm(64),
                 t0=nn.Linear(200, 256), tn0=nn.LayerNorm(256), t1=nn.Linear(256, 256), tn1=nn.LayerNorm(256),
                 alfa=nn.Linear(256, 3), beta=nn.Linear(256, 3))
        self.c = nn.ModuleDict(c)

    def forward(self, lidar, est):
        c, F = self.c, nn.functional
        x = lidar
        for k in ("c0", "c1", "c2"):
            x = F.elu(c[k](x))
        x = c["ln"](c["l"](x.flatten(1)))
        d = torch.zeros(1, 50, device=x.device)               # sin obstáculos móviles
        d = c["dn0"](F.leaky_relu(c["d0"](d)))
        d = c["dn1"](F.leaky_relu(c["d1"](d))).expand(len(x), -1)
        f = c["tn0"](F.leaky_relu(c["t0"](torch.cat([x, d, est], 1))))
        f = c["tn1"](F.leaky_relu(c["t1"](f)))
        return 1 + F.softplus(c["alfa"](f))[:, :2], 1 + F.softplus(c["beta"](f))[:, :2]   # la vertical no se usa

    def velocidad(self, a, b, muestra=None):
        return 2 * self.vmax * (a / (a + b) if muestra is None else muestra) - self.vmax

    def cargar(self, ruta):
        with np.load(ruta) as z, torch.no_grad():
            for k, m in self.c.items():
                m.weight.copy_(torch.as_tensor(z[k + "_w"]))
                m.bias.copy_(torch.as_tensor(z[k + "_b"]))
            return {k: float(z[k]) for k in ("escala", "vmax") if k in z.files}

    def guardar(self, ruta, escala):
        w = {}
        for k, m in self.c.items():
            w[k + "_w"], w[k + "_b"] = m.weight.detach().cpu().numpy(), m.bias.detach().cpu().numpy()
        np.savez(ruta, escala=escala, vmax=self.vmax, **w)


class Critico(nn.Module):
    def __init__(self):
        super().__init__()
        self.r = nn.Sequential(*mlp(36 + 8 + 5, 256, 256), nn.Linear(256, 1))

    def forward(self, lidar, est, priv):
        return self.r(torch.cat([lidar[:, 0, :, 1], est, priv], 1))[:, 0]


def resumen(cuentas):
    n = max(cuentas["n"], 1)
    return "llega %.1f %%, choca %.1f %%, agota %.1f %%, %.2f m/s de avance (%d vuelos)" % (
        100 * cuentas["llega"] / n, 100 * cuentas["choque"] / n, 100 * cuentas["agotado"] / n,
        cuentas["m"] / max(cuentas["s"], 1e-6), n)


@torch.no_grad()
def probar(actor, mundos, escala, n=8192, semilla=5, dev="cuda", por_tipo=False):
    """El PRIMER vuelo de cada dron, con la media de la política (como al volar)."""
    env = E.Entorno(mundos, n, dev, escala, semilla)
    vivo = torch.ones(n, dtype=torch.bool, device=dev)
    c = dict(n=n, llega=0, choque=0, agotado=0, m=0.0, s=0.0)
    tipos = {}
    for k in range(800):                                 # 40 s: el que no ha llegado está atascado
        l, e = env.observar()
        _, fin, info = env.avanzar(actor.velocidad(*actor(l, e)))
        q = fin & vivo
        for x in ("llega", "choque", "agotado"):
            c[x] += int((info[x] & q).sum())
        ok = q & info["llega"]
        c["m"] += float(info["D0"][ok].sum())
        c["s"] += float(info["tiempo"][ok].sum())
        if por_tipo:
            for i in range(len(E.TIPOS)):
                z = q & (info["tipo"] == i)
                a = tipos.setdefault(i, [0, 0, 0, 0.0, 0.0])
                a[0] += int(z.sum()); a[1] += int((z & info["choque"]).sum()); a[2] += int((z & info["agotado"]).sum())
                a[3] += float(info["D0"][z & ok].sum()); a[4] += float(info["tiempo"][z & ok].sum())
        vivo &= ~fin
        if not vivo.any():
            break
        env.reiniciar(fin)
    c["agotado"] += int(vivo.sum())
    for i, a in tipos.items():
        print("   %-18s choca %4.1f %%  agota %4.1f %%  %.2f m/s" % (
            " ".join(E.TIPOS[i]), 100 * a[1] / max(a[0], 1), 100 * a[2] / max(a[0], 1), a[3] / max(a[4], 1e-6)))
    return c


def entrenar(a, mundos, val):
    dev = "cuda"
    torch.manual_seed(a.semilla)
    actor, critico = Actor(a.vmax).to(dev), Critico().to(dev)
    actor.cargar(a.inicio)
    oa = torch.optim.Adam(actor.parameters(), lr=a.lr, eps=1e-5)
    oc = torch.optim.Adam(critico.parameters(), lr=1e-3, eps=1e-5)
    env = E.Entorno(mundos, a.n, dev, a.escala, a.semilla, c_tiempo=a.tiempo)
    T, N, gam, lam = a.T, a.n, 0.995, 0.95
    ESC = 0.05                                          # escala de la recompensa para el crítico
    l, e = env.observar()
    c = env.privilegiado()
    t0, lr = time.time(), a.lr
    acum = dict(n=0, llega=0, choque=0, agotado=0, m=0.0, s=0.0)
    mejor = -1e9
    for it in range(a.pasos):
        B = {k: [] for k in ("l", "e", "c", "x", "lp", "r", "f", "v")}
        with torch.no_grad():
            for k in range(T):
                al, be = actor(l, e)
                dist = torch.distributions.Beta(al, be)
                x = dist.sample().clamp(1e-4, 1 - 1e-4)
                v = critico(l, e, c)
                r, fin, info = env.avanzar(actor.velocidad(al, be, x))
                # agotar el tiempo no es un estado terminal del problema, pero su castigo ya va en la recompensa
                for q, y in zip(("l", "e", "c", "x", "lp", "r", "f", "v"),
                                (l[:, 0, :, 1], e, c, x, dist.log_prob(x).sum(1), r * ESC, fin, v)):
                    B[q].append(y)
                acum["n"] += int(fin.sum())
                for q in ("llega", "choque", "agotado"):
                    acum[q] += int(info[q].sum())
                acum["m"] += float(info["D0"][info["llega"]].sum())
                acum["s"] += float(info["tiempo"][info["llega"]].sum())
                env.reiniciar(fin)
                l, e = env.observar()
                c = env.privilegiado()
            vs = critico(l, e, c)
            V, R, Fi = torch.stack(B["v"]), torch.stack(B["r"]), torch.stack(B["f"]).float()
            adv, g = torch.zeros_like(R), 0.0
            for k in reversed(range(T)):
                sig = vs if k == T - 1 else V[k + 1]
                g = R[k] + gam * sig * (1 - Fi[k]) - V[k] + gam * lam * (1 - Fi[k]) * g
                adv[k] = g
            ret = (adv + V).flatten()
            adv = adv.flatten()
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        D = {q: torch.cat(B[q]) for q in ("l", "e", "c", "x", "lp")}
        calienta = it < a.calienta                      # primero solo el crítico: no estropear la política buena
        kls = []
        for ep in range(4):
            for idx in torch.randperm(N * T, device=dev).split(a.lote):
                L = D["l"][idx]
                L = torch.stack([torch.zeros_like(L), L, L, L], -1)[:, None]
                lc = nn.functional.smooth_l1_loss(critico(L, D["e"][idx], D["c"][idx]), ret[idx])
                oc.zero_grad(set_to_none=True)
                lc.backward()
                nn.utils.clip_grad_norm_(critico.parameters(), 1.0)
                oc.step()
                if calienta:
                    continue
                al, be = actor(L, D["e"][idx])
                dist = torch.distributions.Beta(al, be)
                d = dist.log_prob(D["x"][idx]).sum(1) - D["lp"][idx]
                rt = d.exp()
                A = adv[idx]
                la = -torch.minimum(rt * A, rt.clamp(0.85, 1.15) * A).mean() - a.entropia * dist.entropy().sum(1).mean()
                oa.zero_grad(set_to_none=True)
                la.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                oa.step()
                kls.append(((rt - 1) - d).mean().detach())
        if kls:                                          # paso adaptado a la divergencia KL
            kl = float(torch.stack(kls).mean())
            lr = min(max(lr * (0.8 if kl > 0.012 else 1.1 if kl < 0.006 else 1.0), 2e-5), 6e-4)
            for gr in oa.param_groups:
                gr["lr"] = lr
        if (it + 1) % a.cada == 0 or it == a.pasos - 1:
            m = probar(actor, val, a.escala)
            n = m["n"]
            # nota: segundos por 50 m más 60 s por vuelo chocado (en % de vuelos) y 40 por agotado
            nota = -(50 * m["s"] / max(m["m"], 1e-6) + 60 * m["choque"] / n * 5 + 40 * m["agotado"] / n * 5)
            marca = ""
            if nota > mejor:
                mejor, marca = nota, " *"
                actor.guardar(a.out, a.escala)
            actor.guardar(a.out.replace(".npz", "_ultimo.npz"), a.escala)
            print("%4d %6.1fM %5.0fs lr %.0e | entrena: %s | val: %s | nota %.2f%s" % (
                it + 1, (it + 1) * N * T / 1e6, time.time() - t0, lr, resumen(acum), resumen(m), nota, marca), flush=True)
            acum = dict(n=0, llega=0, choque=0, agotado=0, m=0.0, s=0.0)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--mundos", required=True)
    p.add_argument("--val", default=None)
    p.add_argument("--generar", type=int, default=0)
    p.add_argument("--semilla0", type=int, default=E.SEMILLA0)
    p.add_argument("--probar", default=None)
    p.add_argument("--inicio", default=os.path.join(RAIZ, "dron", "modelos", "navrl.npz"))
    p.add_argument("--out", default="navrl_x650.npz")
    p.add_argument("--escala", type=float, default=3.0)
    p.add_argument("--vmax", type=float, default=2.6, help="límite de la acción por eje, en unidades de la red")
    p.add_argument("--pasos", type=int, default=300)
    p.add_argument("--calienta", type=int, default=15)
    p.add_argument("--cada", type=int, default=20)
    p.add_argument("--n", type=int, default=8192)
    p.add_argument("--T", type=int, default=24)
    p.add_argument("--lote", type=int, default=24576)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--entropia", type=float, default=1e-3)
    p.add_argument("--tiempo", type=float, default=0.1, help="castigo por decisión (0,05 s), en metros de avance")
    p.add_argument("--semilla", type=int, default=0)
    a = p.parse_args()
    if a.generar:
        t = time.time()
        m = E.generar(a.generar, a.semilla0)
        np.savez(a.mundos, **m)
        print("%d mundos en %.0f s → %s" % (len(m["tipo"]), time.time() - t, a.mundos))
        return
    with np.load(a.mundos) as z:
        mundos = dict(z)
    if a.probar:
        actor = Actor(a.vmax).cuda()
        actor.cargar(a.probar)
        t = time.time()
        c = probar(actor, mundos, a.escala, por_tipo=True)
        print(resumen(c), "(%.0f s)" % (time.time() - t))
        return
    with np.load(a.val) as z:
        val = dict(z)
    entrenar(a, mundos, val)


if __name__ == "__main__":
    main()
