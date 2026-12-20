"""INDI (inversión dinámica no lineal incremental) y lo que necesita para ser honesto: filtros, defectos del dron real y
el estimador del empuje de vuelo estacionario de PX4.

En vez de fiarse de un modelo del dron (masa, inercias, arrastre, viento), el INDI MIDE la aceleración que tiene de
verdad y corrige solo el incremento que falta (Smeur, Chu y de Croon, TU Delft, JGCD 2016; Tal y Karaman, MIT,
T-CST 2021). Lo que el modelo no sabe (ráfagas, carga, un motor flojo, el centro de gravedad desplazado) aparece en
la medida y se compensa en el siguiente ciclo. Sun et al. (UZH, T-RO 2022) midieron en vuelo real que un lazo
interno INDI reduce el error de seguimiento en más de un 78 % (ver docs/INVESTIGACION.md).

Dos variantes (`Simulation(indi=...)` o DRON_INDI):

  "acc"   INDI EN ACELERACIÓN (en cascada, Smeur, de Croon y Chu, CEP 2018: rechazo de ráfagas). Lo que pide el
          control de posición es la aceleración TOTAL; la fuerza externa (arrastre, viento, error de masa) se mide:
              d = LPF(acelerómetro) − LPF(empuje aplicado / masa − g)
              vector de empuje = a_pedida + g − d
          Las dos señales pasan por el MISMO filtro (si no, el retraso de una se toma por perturbación). HÍBRIDO
          con el modelo: al medido se le resta el arrastre del modelo pasado por el mismo filtro y se sigue sumando
          la prealimentación del arrastre a la velocidad pedida (control.DRAG_FF). Así lo que el modelo ya sabe
          (el arrastre al cambiar de velocidad o de rumbo) llega sin el retraso del filtro, y el INDI solo corrige
          lo que el modelo no sabe (viento, ráfagas, masa, motores). Sin esto, siguiendo un círculo sin viento iba
          peor que el PID (0,18 frente a 0,14 m): el filtro retrasa el arrastre al girar. Corre POR ENCIMA de PX4
          (en el ordenador de a bordo, mandando la aceleración en modo offboard): puede ir tal cual al dron real.
  "rate"  INDI EN VELOCIDAD ANGULAR, en lugar del PID de mc_rate_control:
              α_deseada = K·(ω_pedida − ω)
              par = LPF(par aplicado) + J·(α_deseada − LPF(dω/dt))
          El par aplicado sale de las RPM de los motores (telemetría DShot de los ESC). PX4 no lo trae (su lazo es
          PID); haría falta portar el módulo al firmware. Se mide para saber cuánto nos perdemos.
  "ambos" las dos.

DEFECTOS DEL DRON REAL (`Simulation(defects=True)` o DRON_DEFECTS=1; sin ellos el dron del simulador es perfecto y el
INDI no tiene nada que corregir que el PID no corrija ya):
  * cada motor+hélice empuja distinto a las mismas RPM: ±4 % (ESTIMADO: tolerancia de fabricación y equilibrado de
    hélices; la telemetría de RPM no lo ve, el acelerómetro sí);
  * centro de gravedad desplazado hasta 2,5 cm (ESTIMADO: la batería y la carga nunca quedan centradas);
  * giróscopo con ruido de 0,005 rad/s (ESTIMADO: el del ICM-42688 es ~0,001 rad/s a 1 kHz; el resto, vibración tras
    el filtro de PX4) y acelerómetro con 0,3 m/s² de vibración tras el filtro (ESTIMADO);
  * error de actitud del estimador al pasar el acelerómetro a ejes del mundo: 0,5° que cambia despacio (Gauss-Markov,
    τ 20 s; ESTIMADO, EKF2 da ~0,5-1°): en estacionario es un error de ~0,09 m/s² en horizontal.
  Con defectos, el PID y el INDI vuelan con el mismo ruido: la comparación es justa.

CARGA QUE SE SUELTA (`Simulation(drop_at=t)`): a los t s la carga útil cae (el kit de rescate). La masa real baja
de golpe; el autopiloto sigue creyendo la de antes hasta que su ESTIMADOR DEL EMPUJE DE ESTACIONARIO
(mc_hover_thrust_estimator de PX4, MPC_USE_HTE = 1 por defecto) la aprende: aquí, masa = empuje vertical aplicado /
(aceleración vertical medida + g), filtrada con τ ≈ 2 s (ESTIMADO, el de PX4 converge en 1-3 s).
"""
import math
import os
import random

import numpy as np

from .params import G

MODES = ("no", "acc", "rate", "ambos")
MODE = os.environ.get("DRON_INDI", "acc")   # por defecto, la que puede ir al dron real (medido: docs/HITOS.md, hito 24)
DEFECTS = os.environ.get("DRON_DEFECTS", "0") == "1"
ACC_HZ = float(os.environ.get("DRON_INDI_ACC_HZ", 4.0))     # filtro de la variante en aceleración
RATE_HZ = float(os.environ.get("DRON_INDI_RATE_HZ", 30.0))  # filtro de la variante en velocidad angular
MOTOR_TOL = 0.04          # ± fracción de empuje entre motores (ESTIMADO)
CG_MAX = 0.025            # m de desplazamiento del centro de gravedad (ESTIMADO)
GYRO_NOISE = 0.005        # rad/s (ESTIMADO, con vibración)
ACC_VIB = 0.3             # m/s² (ESTIMADO, vibración tras el filtro)
ATT_ERR = math.radians(0.5)   # rad, error de actitud del estimador (ESTIMADO)
HTE_TAU = 2.0             # s, estimador del empuje de estacionario (ESTIMADO)
D_MAX = np.array([6.0, 6.0, 4.0])   # m/s²: la perturbación medida se acota (un golpe no es viento)


def check(mode: str) -> str:
    if mode not in MODES:
        raise ValueError("INDI desconocido %r (opciones: %s)" % (mode, ", ".join(MODES)))
    return mode


def make_defects(seed: int):
    """Defectos de un dron concreto (los mismos para todas las variantes con la misma semilla)."""
    rng = random.Random(seed * 7919 + 13)
    eff = tuple(1.0 + rng.uniform(-MOTOR_TOL, MOTOR_TOL) for _ in range(4))
    a, r = rng.uniform(-math.pi, math.pi), CG_MAX * math.sqrt(rng.random())
    return {"eff": eff, "cg": (r * math.cos(a), r * math.sin(a)), "gyro": GYRO_NOISE, "acc_vib": ACC_VIB}


class LowPass2:
    """Butterworth de 2º orden (discretización de Tustin), el filtro que usan los INDI reales (y PX4 en el giróscopo).
    Sobre listas de floats: corre a 1 kHz en el bucle interno y con arrays de numpy de 3 elementos iba lento."""

    def __init__(self, hz: float, dt: float, dim: int = 3):
        w = math.tan(math.pi * min(hz * dt, 0.45))
        k = 1.0 + math.sqrt(2.0) * w + w * w
        self.b0, self.b1 = w * w / k, 2 * w * w / k
        self.a1, self.a2 = 2 * (w * w - 1) / k, (1 - math.sqrt(2.0) * w + w * w) / k
        self.dim = dim
        self.s = None             # [x1, x2, y1, y2] por componente

    def reset(self, x=None):
        self.s = None if x is None else [[float(v)] * 4 for v in x]

    def __call__(self, x):
        if self.s is None:
            self.reset(x)
        b0, b1, a1, a2 = self.b0, self.b1, self.a1, self.a2
        out = []
        for i, s in enumerate(self.s):
            xi = float(x[i])
            y = b0 * (xi + s[1]) + b1 * s[0] - a1 * s[2] - a2 * s[3]
            s[1], s[0], s[3], s[2] = s[0], xi, s[2], y
            out.append(y)
        return out


class AccelINDI:
    """INDI en aceleración (por encima del autopiloto): mide la fuerza externa por kilo con el acelerómetro."""

    def __init__(self, dt: float, hz: float = ACC_HZ):
        self.f_meas = LowPass2(hz, dt)
        self.f_thr = LowPass2(hz, dt)
        self.d = np.zeros(3)

    def reset(self):
        self.f_meas.reset()
        self.f_thr.reset()
        self.d = np.zeros(3)

    def update(self, acc_meas, thrust_acc_vec, model_acc=(0.0, 0.0, 0.0)):
        """acc_meas: aceleración medida (mundo, sin el sesgo estimado). thrust_acc_vec: empuje aplicado / masa que
        cree el autopiloto, en ejes del mundo. model_acc: lo que el modelo ya prealimenta (el arrastre a la
        velocidad actual). Devuelve la perturbación que el modelo NO explica (m/s²)."""
        am = self.f_meas(acc_meas)
        tx, ty, tz = thrust_acc_vec
        mx, my, mz = model_acc
        at = self.f_thr((tx + mx, ty + my, tz + mz - G))
        self.d = np.clip(np.array(am) - np.array(at), -D_MAX, D_MAX)
        return self.d


class AttitudeError:
    """Error lento del estimador de actitud (ver ATT_ERR): lo que se equivoca el acelerómetro pasado a ejes del mundo."""

    def __init__(self, rng: random.Random, sigma: float = ATT_ERR, tau: float = 20.0):
        self.rng, self.sigma, self.tau = rng, sigma, tau
        self.e = [rng.gauss(0, sigma), rng.gauss(0, sigma)]

    def step(self, dt: float, specific_z: float):
        a = dt / self.tau
        k = self.sigma * math.sqrt(2 * a)
        self.e = [x * (1 - a) + k * self.rng.gauss(0, 1) for x in self.e]
        return np.array([self.e[0] * specific_z, self.e[1] * specific_z, 0.0])


class HoverThrustEstimator:
    """Estimador del empuje de estacionario (mc_hover_thrust_estimator de PX4), como la masa efectiva que ve el
    autopiloto: masa = empuje vertical aplicado (telemetría de RPM) / (aceleración vertical medida + g). Es una medida
    directa, que no depende de lo que pida el control (una primera versión comparaba lo pedido con lo medido y, con
    el INDI corrigiendo, se quedaba con la masa de antes de soltar la carga). Incluye la eficiencia real de los
    motores: es justo lo que necesita el mezclador. Solo aprende cerca del estacionario (como PX4)."""

    def __init__(self, dt: float, mass: float, tau: float = HTE_TAU):
        self.m = mass
        self.lo, self.hi = 0.4 * mass, 1.6 * mass
        self.a = dt / tau
        self.f = LowPass2(2.0, dt, dim=2)

    def update(self, force_z: float, az_meas: float, on_ground: bool):
        if on_ground:
            self.f.reset()
            return self.m
        fz, az = self.f((force_z, az_meas))
        if abs(az) < 2.0 and fz > 0:
            m = fz / (az + G)
            self.m = min(self.hi, max(self.lo, self.m + self.a * (m - self.m)))
        return self.m
