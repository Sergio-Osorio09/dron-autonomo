"""Localización respecto al mapa en el almacén (dron/localization.py) y margen reducido cuando no hay camino."""
import math

import numpy as np

from dron import mission
from dron.localization import KnownMap, MapLocalizer
from dron.sensors import depth_dirs, depth_down_dirs, ray_dirs
from dron.sim import Simulation
from dron.world import make_world

RMAX = 12.0


def _barrido(w, p, rng, yaw=0.0):
    """Ecos (con su ruido) desde la posición real `p`, orientados con un error de rumbo `yaw`."""
    D = np.concatenate([np.array([d for _, d in ray_dirs(0.4)]), depth_dirs(0.4)[::6], depth_down_dirs(0.4)[::6]])
    d = w.rays(p, D, RMAX)
    m = np.where(d < RMAX - 1e-6, d + rng.normal(0, 0.02 * d + 0.02), RMAX)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([c * D[:, 0] - s * D[:, 1], s * D[:, 0] + c * D[:, 1], D[:, 2]], 1), m


def test_known_map_distance_and_gradient():
    w = make_world("almacen", 3, density="máxima")
    K = KnownMap(w)
    rng = np.random.default_rng(0)
    P = np.column_stack([rng.uniform(1, 89, 400), rng.uniform(1, 59, 400), rng.uniform(0.5, 9.5, 400)])
    r, G = K.query(P)
    fuera = r > 0
    esperado = [min(p[2], min(o.distance(p) for o in w.obstacles)) for p in P[fuera]]
    assert np.allclose(r[fuera], esperado, atol=1e-6)
    assert np.allclose(np.linalg.norm(G, axis=1), 1.0)
    # el gradiente es el de verdad (diferencias finitas), donde la superficie más cercana no cambia
    h = 1e-5
    num = np.stack([(K.query(P + h * e)[0] - K.query(P - h * e)[0]) / (2 * h) for e in np.eye(3)], 1)
    assert (np.abs(num - G).max(1) < 1e-3).mean() > 0.97


def test_localizer_recovers_drift_and_heading_from_the_echoes():
    """Una deriva de 25 cm y 1,5° de rumbo se corrige con unos cuantos barridos desde un pasillo cruzado."""
    w = make_world("almacen", 3, density="máxima")
    p = np.array([8.0, 30.0, 3.0])                              # zona de carga: ve estanterías, palés y paredes
    assert w.clearance(p) > 1.0
    rng = np.random.default_rng(1)
    deriva, rumbo = np.array([0.2, -0.15, 0.05]), math.radians(1.5)
    L = MapLocalizer(KnownMap(w))
    L.P[:3, :3] = np.eye(3) * 0.3 ** 2
    for _ in range(15):
        D, d = _barrido(w, p, rng, rumbo)
        L.scan(L.correct(p + deriva), D, d, RMAX)
    e = L.correct(p + deriva) - p
    assert np.linalg.norm(e) < 0.06, e
    assert abs(math.degrees(L.b[3] - rumbo)) < 0.5


def test_localizer_ignores_scans_that_do_not_look_like_the_map():
    w = make_world("almacen", 3, density="máxima")
    L = MapLocalizer(KnownMap(w))
    D = np.array([d for _, d in ray_dirs(0.0)])
    p = np.array([8.0, 30.0, 5.0])
    d = np.minimum(w.rays(p, D, RMAX) * 0.5, 4.0)              # algo que no está en el mapa por todas partes
    assert L.scan(p, D, d, RMAX) is None and np.allclose(L.b, 0.0)


def test_warehouse_flight_knows_where_it_is():
    """Vuelo entero en el almacén estrecho: el VIO se va casi 1 m y la posición estimada no."""
    s = Simulation(seed=9014, level="almacen", density="máxima")
    lateral = []
    while not s.done:
        s.step(0.2)
        lateral.append(abs(s.est.p[1] - s.drone.p[1]))         # a través de los pasillos: lo que lo mete en una estantería
    assert s.status == "success"
    assert np.linalg.norm(s.sensors.vio_drift[:2]) > 0.5
    assert np.quantile(lateral, 0.95) < 0.2


def test_blocked_drone_tries_a_smaller_margin():
    """Mapa desconocido, pasillo de 2,4 m: con celdas de 1 m no hay camino con el margen de siempre. Ya no se queda
    flotando sobre la plataforma hasta agotar el tiempo."""
    s = Simulation(seed=9001, level="almacen", density="máxima", map_mode="desconocido")
    while not s.done:
        s.step(0.2)
    assert s.status == "success" and s.mission.tight in mission.TIGHT_M


def test_guided_pilot_goes_where_it_sees_the_pad():
    """Mapa desconocido (deriva sin corregir): la red iba al destino calculado al despegar, ya a ~1 m, y se quedaba
    flotando sobre la estantería con la plataforma a la vista. Ahora va a donde la ve."""
    s = Simulation(seed=9011, pilot="navrl_x650", level="almacen", density="máxima", map_mode="desconocido")
    while not s.done:
        s.step(0.2)
    assert s.status == "success" and s.mission.pad_seen
    assert np.linalg.norm(s.mission.traj.P[-1][:2] - s.mission.pad_est) > 0.5      # el destino del despegue, corrido


def test_aim_point_stays_close_on_steep_segments():
    """Un camino que baja 4,5 m a un pasillo y sigue por él: con la mira a 6 m, el punto quedaba ya al fondo, más allá del
    hueco. En tramos empinados se acerca a 4 m; en llano se queda donde dice el piloto."""
    s = Simulation(seed=9011, pilot="navrl_x650", level="almacen", density="máxima", map_mode="desconocido")
    m, p = s.mission, np.array([50.0, 30.0, 7.0])
    m.guide_t = 1e9                                            # sin recalcular el camino: se prueba con uno a mano
    baja = [[50.0, 30.0, z] for z in np.arange(7.0, 2.4, -0.5)]
    m.guide = np.array(baja + [[50.0 + x, 30.0, 2.5] for x in range(1, 12)])
    assert np.linalg.norm(m._guide_point(0.0, p, m.guide[-1], 6.0) - p) < 4.6
    m.guide = np.array([[50.0 + x, 30.0, 7.0] for x in range(12)])
    assert np.linalg.norm(m._guide_point(0.0, p, m.guide[-1], 6.0) - p) >= 6.0
