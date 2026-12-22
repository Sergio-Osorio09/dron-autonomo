"""Física de 6 grados de libertad con cuatro motores (dynamics.Multirotor6DOF) y el autopiloto interno de PX4."""
import math

import numpy as np
import pytest

from dron.dynamics import Multirotor6DOF
from dron.params import G, PROFILES, with_payload
from dron.world import make_world

DT = 0.005
WORLD = make_world("mixto", 5)


def hover(key):
    d = Multirotor6DOF(PROFILES[key], (20.0, 20.0, 0.0), 0.0)
    d.cmd_thrust, d.cmd_z = G * 1.2, np.array([0.0, 0.0, 1.0])
    for _ in range(200):
        d.step(DT, np.zeros(3), WORLD)
    d.cmd_thrust = G
    for _ in range(200):
        d.step(DT, np.zeros(3), WORLD)
    return d


@pytest.mark.parametrize("key", list(PROFILES))
def test_hover_shares_thrust_equally(key):
    d = hover(key)
    assert not d.on_ground and max(d.u) - min(d.u) < 0.02          # los cuatro motores, iguales
    assert abs(sum(d.f) - PROFILES[key].mass * G) < 0.05 * PROFILES[key].mass * G   # sostienen el peso


@pytest.mark.parametrize("key", list(PROFILES))
def test_tilt_step_is_fast_and_does_not_overshoot(key):
    d = hover(key)
    th = math.radians(15)
    d.cmd_thrust, d.cmd_z = G / math.cos(th), np.array([0.0, -math.sin(th), math.cos(th)])
    tilts = []
    for _ in range(200):
        d.step(DT, np.zeros(3), WORLD)
        tilts.append(math.degrees(d.tilt))
    t90 = next(i for i, t in enumerate(tilts) if t > 13.5) * DT
    assert t90 < 0.4 and max(tilts) < 16.0                           # MC_ROLL_P 6,5: ~0,25 s, sin pasarse
    assert d.R[1, 2] < -0.2                                         # se inclina hacia donde se pide (−y)


@pytest.mark.parametrize("key", list(PROFILES))
def test_yaw_turn_with_px4_profile(key):
    d = hover(key)
    d.cmd_yaw = math.pi / 2
    yaws = []
    for _ in range(800):
        d.step(DT, np.zeros(3), WORLD)
        yaws.append(math.degrees(d.yaw))
    assert max(yaws) < 95.0 and abs(yaws[-1] - 90.0) < 3.0          # MPC_YAWRAUTO_ACC: sin pasarse de rumbo


def test_mixer_sacrifices_yaw_before_roll_and_pitch():
    d = hover("px4")
    d.cmd_thrust = G * 1.9                                           # casi todo el empuje: poco margen
    th = math.radians(30)
    d.cmd_z = np.array([math.sin(th), 0.0, math.cos(th)])
    d.cmd_yaw = math.pi
    for _ in range(40):
        d.step(DT, np.zeros(3), WORLD)
    thr, roll, pitch, yawc = d.sticks
    assert all(0.0 <= u <= 1.0 for u in d.u)
    assert abs(yawc) <= 0.05                                         # la guiñada es lo primero que cede
    assert d.tilt > math.radians(10)                                 # la inclinación sí se consigue


def test_payload_makes_the_x650_heavier_and_is_limited_by_max_takeoff_weight():
    """Carga útil: más masa, menos empuje por kilo; el X650 no despega con 4 kg (pasaría de sus 6,3 kg)."""
    from dron.params import with_payload
    p = PROFILES["x650"]
    q = with_payload(p, 2.0)
    assert q.mass == pytest.approx(p.mass + 2.0) and q.twr < p.twr and q.hover_power_w > p.hover_power_w
    assert q.mass * q.twr == pytest.approx(p.mass * p.twr)          # el empuje máximo no cambia
    with pytest.raises(ValueError):
        with_payload(p, 4.0)


def test_x650_does_not_take_off_when_the_forecast_gust_is_above_its_limit():
    """Comprobación de viento (params.gust_peak, como COM_WIND_MAX de PX4): racha prevista = viento × (1 + 0,6 × nivel)."""
    from dron.sim import Simulation
    assert Simulation(profile="x650", wind_speed=10, gusts=1, seed=1).status == "grounded"   # 16 m/s > 13
    assert Simulation(profile="x650", wind_speed=8, gusts=1, seed=1).status == "flying"      # 12,8 m/s
    assert Simulation(profile="x650", wind_speed=12, gusts=0, seed=1).status == "flying"     # sin ráfagas


def test_wind_limit_drops_with_payload():
    """Con carga le queda menos empuje para inclinarse contra el viento, y más aún con la batería a media carga: el
    límite de racha baja con los kilos (13 m/s sin carga, ~5 con 2,5 kg), y si no despega lo dice con la carga."""
    from dron.sim import Simulation
    lim = [Simulation(profile="x650", payload=kg, seed=1).gust_limit for kg in (0.0, 0.5, 1.0, 2.0, 2.5)]
    assert lim[0] == 13.0 and lim[0] > lim[1] > lim[2] > lim[3] > lim[4] and 4.5 < lim[4] < 6.0
    s = Simulation(profile="x650", payload=2.5, wind_speed=6, gusts=0, seed=1)
    assert s.status == "grounded" and "2,5 kg" in s.cause
    assert Simulation(profile="x650", payload=2.5, wind_speed=4, gusts=0, seed=1).status == "flying"


def test_battery_sag_reduces_max_thrust_as_it_empties():
    """La tensión baja con la descarga: el empuje máximo disponible cae del principio al final del vuelo. El nominal
    del X650 es el del banco de T-Motor a 3,7 V/celda: con la batería llena da más, nunca más que a 4,2 V."""
    d = Multirotor6DOF(PROFILES["x650"], (20.0, 20.0, 0.0), 0.0)
    d.energy_wh = 0.0
    lleno = d._battery_factor()
    d.energy_wh = PROFILES["x650"].battery_wh * 0.9
    casi_vacio = d._battery_factor()
    assert 1.0 < lleno <= (4.2 / 3.7) ** 2 + 1e-9 and casi_vacio < lleno - 0.1


def test_x650_hovers_holybro_max_takeoff_weight_at_70_percent():
    """Holybro: el X650 despega con 6,3 kg al 70 % de acelerador. Con la batería llena, a tope de empuje (la tensión
    cae por la corriente), en estacionario con 6,3 kg usa ~70 % del empuje que tiene."""
    p = with_payload(PROFILES["x650"], 6.3 - PROFILES["x650"].mass)
    d = Multirotor6DOF(p, (20.0, 20.0, 0.0), 0.0)
    d.energy_wh = 0.0
    d.thrust = G
    hover = d._battery_factor()
    for _ in range(30):                  # a tope: la corriente baja la tensión, y la tensión el empuje
        d.thrust = p.twr * G * d._battery_factor()
    assert 0.65 < 1.0 / (p.twr * hover) < 0.75 and 1.3 < p.twr * d._battery_factor() < 1.45


def test_ground_effect_boosts_thrust_near_the_floor_only():
    """El efecto suelo (Cheeseman-Bennett) sube el empuje cerca del suelo y es ~1 a altura de vuelo."""
    from dron.dynamics import ground_effect
    p = PROFILES["x650"]
    assert ground_effect(p, 0.1) > 1.02          # a 0,1 m, empuja más
    assert ground_effect(p, 0.1) <= 1.15         # acotado
    assert abs(ground_effect(p, 5.0) - 1.0) < 1e-3   # a 5 m, nada
