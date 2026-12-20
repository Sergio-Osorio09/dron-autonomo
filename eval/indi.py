"""Prueba del INDI (dron/indi.py) frente al control de PX4, en maniobras de rescate con el dron de entrenamiento.

Todas con los DEFECTOS del dron real (motores ±4 %, centro de gravedad desplazado, ruido del giróscopo y vibración del
acelerómetro), los mismos para cada variante con la misma semilla, y con las ganancias del autotune. Como
eval/maniobras.py, se prueba el control con el estado real (no la estimación), en campo abierto.

  estacionario   mantenerse quieto 30 s a 6 m sobre un punto (soltar un kit, mirar a una víctima) con viento y
                 ráfagas: error de posición RMS y máximo
  círculo        seguir un círculo de 8 m de radio a 6 m/s con viento: error RMS y máximo
  soltar carga   en estacionario, la carga útil (2 kg) cae de golpe: cuánto sube y cuánto tarda en volver a < 0,3 m
  hélice         una hélice dañada empuja un 15 % menos (se rompe a los 5 s, en estacionario con viento): error
                 RMS y máximo y si sigue en el aire

Variantes: no (PID de PX4 + prealimentación del arrastre), acc (INDI en aceleración, encima de PX4), rate (INDI en
velocidad angular, en lugar del PID de PX4), ambos.

    python eval/indi.py --n 20 --jobs 10
    python eval/indi.py --n 20 --scenarios estacionario --wind 6 --gusts 2
"""
import argparse
import dataclasses
import json
import math
import os
import random
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dron import indi  # noqa: E402
from dron.control import PositionController  # noqa: E402
from dron.dynamics import Multirotor6DOF  # noqa: E402
from dron.params import G, PROFILES, with_payload  # noqa: E402
from dron.wind import Wind  # noqa: E402
from eval.maniobras import open_world  # noqa: E402

DT = 0.005
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VARIANTS = ("no", "acc", "rate", "ambos")


def autotune_genes(key):
    try:
        with open(os.path.join(ROOT, "dron", "autotune.json"), encoding="utf-8") as f:
            return json.load(f).get(key, {}).get("genes", {})
    except OSError:
        return {}


class Rig:
    """Dron + control + viento + acelerómetro, con una variante del INDI."""

    def __init__(self, key, variant, seed, wind=0.0, gusts=0, payload=0.0, hte=False):
        base = PROFILES[key]
        prof = with_payload(base, payload)
        g = autotune_genes(key)
        inner = dict(prof.inner)
        for k, kk in (("att_p", "att_k"), ("rate_p", "rate_pk"), ("rate_i", "rate_ik"), ("rate_d", "rate_dk")):
            inner[k] *= g.get(kk, 1.0)
        prof = dataclasses.replace(prof, inner=inner)
        self.base = base
        self.w = open_world()
        self.d = Multirotor6DOF(prof, (45.0, 30.0, 0.0), 0.0)
        self.d.configure(indi.make_defects(seed), variant in ("rate", "ambos"), seed)
        self.c = PositionController(prof)
        self.c.kp[:2] *= g.get("xy_p_k", 1.0)
        self.c.kv[:2] *= g.get("vel_p_k", 1.0)
        rnd = random.Random(seed)
        self.wind = Wind(wind, rnd.uniform(0, 360), gusts, seed, self.w)
        self.acc = indi.AccelINDI(DT) if variant in ("acc", "ambos") else None
        self.hte = indi.HoverThrustEstimator(DT, prof.mass) if hte else None
        self.rng = random.Random(seed + 99)
        self.att = indi.AttitudeError(self.rng)
        self.w_now = np.zeros(3)
        self.t = 0.0

    def imu(self):
        """Acelerómetro: ruido, vibración y error de actitud (sin el filtro de Kalman que estima su sesgo: prudente)."""
        a = self.d.a
        return a + self.att.step(DT, float(a[2]) + G) + np.array(
            [self.rng.gauss(0, 0.1) + self.rng.gauss(0, indi.ACC_VIB) for _ in range(3)])

    def step(self, p_ref, v_ref, a_ref):
        d = self.d
        # (la turbulencia de Dryden avanza con la velocidad respecto al AIRE, como en sim.py)
        w = np.array(self.wind.step(d.p, float(np.linalg.norm(d.v - self.w_now)), DT))
        self.w_now = w
        am = self.imu()
        if self.hte is not None:
            d.m_ctrl = self.hte.update(sum(d.f) * float(d.z_body[2]), float(am[2]), d.on_ground)
        if self.acc is not None:
            if d.on_ground:
                self.acc.reset()
                self.c.indi_d = np.zeros(3)
            else:
                self.c.indi_d = self.acc.update(am, (sum(d.f) / d.m_ctrl) * d.z_body, self.c.drag_model(d.v))
        tv = self.c.update(d.p.copy(), d.v.copy(), p_ref, v_ref, a_ref, DT)
        d.cmd_z = tv / np.linalg.norm(tv)
        d.cmd_thrust = float(tv @ d.z_body)
        d.step(DT, w, self.w)
        self.t += DT

    def hold(self, p, T):
        P = []
        for _ in range(int(T / DT)):
            self.step(p, np.zeros(3), np.zeros(3))
            P.append(self.d.p.copy())
            if self.d.crashed:
                break
        return np.array(P)

    def takeoff(self, alt=6.0):
        """Despega y se estabiliza sin viento (el viento empieza después)."""
        z = np.array([45.0, 30.0, alt])
        speed, self.wind.speed = self.wind.speed, 0.0
        g, self.wind.gusts = self.wind.gusts, 0
        self.wind._prep()
        self.hold(z, 6.0)
        self.wind.speed, self.wind.gusts = speed, g
        self.wind._prep()
        return z


def err_stats(P, z):
    if len(P) == 0:
        return math.nan, math.nan
    e = np.linalg.norm(P - z, axis=1)
    return float(np.sqrt(np.mean(e * e))), float(e.max())


def s_hover(variant, seed, wind, gusts):
    r = Rig("x650", variant, seed, wind, gusts)
    z = r.takeoff()
    r.hold(z, 5.0)                      # que el viento llegue a régimen
    P = r.hold(z, 30.0)
    rms, mx = err_stats(P, z)
    return {"rms": rms, "max": mx, "choque": bool(r.d.crashed)}


def s_circle(variant, seed, wind, gusts):
    r = Rig("x650", variant, seed, wind, gusts)
    z = r.takeoff()
    R, v = 8.0, 6.0
    om = v / R
    cen = z + np.array([-R, 0.0, 0.0])
    # entrada suave: 3 s acelerando por la tangente (como haría el planificador)
    errs = []
    T = 3.0 + 2 * math.pi / om * 1.5
    for k in range(int(T / DT)):
        t = k * DT
        s = min(t / 3.0, 1.0)
        ang = om * (t - 1.5) if t > 3.0 else om * (t * t / 6.0)
        omt = om * s
        p = cen + R * np.array([math.cos(ang), math.sin(ang), 0.0])
        vv = omt * R * np.array([-math.sin(ang), math.cos(ang), 0.0])
        acc = -omt * omt * R * np.array([math.cos(ang), math.sin(ang), 0.0])
        if t < 3.0:
            acc = acc + (om / 3.0) * R * np.array([-math.sin(ang), math.cos(ang), 0.0])
        r.step(p, vv, acc)
        if r.d.crashed:
            break
        if t > 5.0:
            errs.append(float(np.linalg.norm(r.d.p - p)))
    e = np.array(errs) if errs else np.array([math.nan])
    return {"rms": float(np.sqrt(np.mean(e * e))), "max": float(e.max()), "choque": bool(r.d.crashed)}


def s_drop(variant, seed, wind, gusts):
    kg = 2.0
    r = Rig("x650", variant, seed, wind, gusts, payload=kg, hte=True)
    z = r.takeoff()
    r.hold(z, 4.0)
    # cae la carga: menos masa e inercia reales (el empuje máximo en newtons no cambia)
    d, b = r.d, r.base
    f_max = d.prof.twr * d.prof.mass
    d.prof = dataclasses.replace(d.prof, mass=b.mass, twr=f_max / b.mass, inertia=b.inertia)
    P = r.hold(z, 12.0)
    up = float((P[:, 2] - z[2]).max()) if len(P) else math.nan
    e = np.linalg.norm(P - z, axis=1)
    back = next((i * DT for i in range(len(e)) if (e[i:] < 0.3).all()), None)
    return {"sube": up, "vuelve": back if back is not None else math.nan, "choque": bool(r.d.crashed)}


def s_prop(variant, seed, wind, gusts):
    r = Rig("x650", variant, seed, wind, gusts)
    z = r.takeoff()
    r.hold(z, 5.0)
    e = list(r.d.eff)
    e[random.Random(seed).randrange(4)] *= 0.85
    r.d.eff = tuple(e)
    P, yaw, tilt = [], [], []
    for _ in range(int(20.0 / DT)):
        r.step(z, np.zeros(3), np.zeros(3))
        P.append(r.d.p.copy())
        yaw.append(abs(math.degrees(r.d.yaw)))
        tilt.append(math.degrees(r.d.tilt))
        if r.d.crashed:
            break
    rms, mx = err_stats(np.array(P), z)
    return {"rms": rms, "max": mx, "rumbo_max": max(yaw), "inclin_max": max(tilt), "choque": bool(r.d.crashed)}


SCENARIOS = {"estacionario": s_hover, "circulo": s_circle, "soltar": s_drop, "helice": s_prop}


def run(args):
    name, variant, seed, wind, gusts = args
    return name, variant, SCENARIOS[name](variant, seed, wind, gusts)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--scenarios", default="estacionario,circulo,soltar,helice")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--wind", type=float, default=8.0)
    ap.add_argument("--gusts", type=int, default=1)
    ap.add_argument("--wind-circle", type=float, default=4.0,
                    help="viento del círculo (con 8 m/s, ir a 6 m/s contra el viento pide 14 m/s de aire: más que "
                         "la velocidad máxima del X650)")
    a = ap.parse_args()
    names, variants = a.scenarios.split(","), a.variants.split(",")
    jobs = [(nm, v, a.seed + i, a.wind_circle if nm == "circulo" else a.wind, a.gusts)
            for nm in names for v in variants for i in range(a.n)]
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        res = list(pool.map(run, jobs))
    print("X650 con defectos, viento %.0f m/s (círculo %.0f), ráfagas %d, %d semillas (media ± desviación; [peor])"
          % (a.wind, a.wind_circle, a.gusts, a.n))
    for nm in names:
        print("\n%s" % nm)
        for v in variants:
            rows = [r for n_, v_, r in res if n_ == nm and v_ == v]
            keys = [k for k in rows[0] if k != "choque"]
            parts = []
            for k in keys:
                xs = [r[k] for r in rows if not math.isnan(r[k])]
                if xs:
                    parts.append("%s %.2f ± %.2f [%.2f]" % (k, statistics.mean(xs),
                                                           statistics.pstdev(xs), max(xs)))
            crashes = sum(r["choque"] for r in rows)
            print("  %-6s %s · choques %d/%d" % (v, " · ".join(parts), crashes, len(rows)))


if __name__ == "__main__":
    main()
