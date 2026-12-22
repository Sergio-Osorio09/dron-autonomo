"""Fase 3: búsqueda de una meta de la que solo se conoce la zona."""
import math

import numpy as np

from dron.search import CELL, Searcher, in_cone, p_detect
from dron.sensors import Sensors
from dron.params import PROFILES
from dron.sim import Simulation
from dron.world import Box, Terrain, World
import random

AREA = (20.0, 60.0, 10.0, 40.0)


def flat_searcher(strategy="bayesiana"):
    return Searcher(AREA, strategy, lambda x, y: 0.0, lambda o, pts: np.ones(len(pts), bool))


def test_detection_model():
    assert abs(float(p_detect(10.0)) - 0.9) < 1e-9          # cerca: 0,9
    assert float(p_detect(50.0)) == 0.0                     # lejos: nada
    assert float(p_detect(20.0)) > float(p_detect(30.0)) > 0
    down_front = np.array([math.cos(math.radians(60)), 0.0, -math.sin(math.radians(60))])
    assert in_cone(down_front, 0.0)[0] and not in_cone(np.array([-1.0, 0.0, 0.0]), 0.0)[0]


def test_bayesian_update_lowers_what_it_sees_and_keeps_a_distribution():
    s = flat_searcher()
    p0 = s.P.copy()
    s.glimpse(np.array([30.0, 25.0, 8.0]), 0.0, None)     # mira hacia +x, hacia abajo
    assert abs(s.P.sum() - 1.0) < 1e-9
    i = int(np.argmin(abs(s.cx - 35.0)))
    j = int(np.argmin(abs(s.cy - 25.0)))
    far = (int(np.argmin(abs(s.cx - 58.0))), int(np.argmin(abs(s.cy - 12.0))))
    assert s.P[i, j] < 0.2 * p0[i, j]                       # lo que ha visto sin encontrarlo baja
    assert s.P[far] > p0[far]                               # y lo que no ha visto sube
    assert 0 < s.covered() < 0.5


def test_occlusion_blocks_detection():
    wall = Box(30, 31, 0, 60, 20.0)
    w = World(Terrain("plano", random.Random(0)), [wall], (5, 5, 0.0), (40.0, 30.0, 0.05), "suelo", "ciudad", 0)
    sen = Sensors(PROFILES["px4"], "ideal", 1)
    behind = sum(sen.detect(np.array([22.0, 30.0, 8.0]), 0.0, w)["rel"] is not None for _ in range(200))
    w.obstacles = []
    clear = sum(sen.detect(np.array([22.0, 30.0, 8.0]), 0.0, w)["rel"] is not None for _ in range(200))
    expected = 200 * float(p_detect(math.hypot(18.0, 7.95)))   # ≈ 0,72 a 19,7 m
    assert behind == 0 and abs(clear - expected) < 25, (behind, clear, expected)


def test_lawnmower_covers_the_area():
    s = flat_searcher("barrido")
    pts = [s.next_goal(np.array([20.0, 10.0, 8.0]))[:2] for _ in range(6)]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    assert min(xs) < 25 and max(xs) > 55                    # pasadas a lo largo del lado largo (x)
    assert len(set(np.round(ys, 1))) >= 2                   # en varias franjas
    assert all(AREA[2] <= y <= AREA[3] for y in ys)


def test_rejected_goals_are_not_proposed_again():
    s = flat_searcher("bayesiana")
    g = s.next_goal(np.array([20.0, 10.0, 8.0]))
    s.reject(g)
    for _ in range(3):
        assert np.linalg.norm(s.next_goal(np.array([20.0, 10.0, 8.0]))[:2] - g[:2]) > 4.0


def test_unseen_roof_is_looked_at_again_from_above():
    """Pasar por la calle no descarta el tejado: al descubrir que la columna es alta, vuelve a estar sin mirar."""
    from dron.search import HIDDEN, ROOF_AGL_MIN
    h, seen = [0.0], [False]
    s = Searcher(AREA, "bayesiana", lambda x, y: h[0] if x > 40 else 0.0, lambda o, p: np.ones(len(p), bool),
                 known=lambda x, y: x <= 40 or seen[0])
    i, j = int(np.argmin(abs(s.cx - 45.0))), int(np.argmin(abs(s.cy - 25.0)))
    street = np.array([40.5, 25.0, 4.0])                   # por debajo del tejado posible (5 m)
    for _ in range(8):
        s.glimpse(street, 0.0, None)
    assert s.Q[i, j] < 0.05 and s.Q2[i, j] > 0.9            # suelo visto; el tejado, no
    assert abs(s.P[i, j] / s.P.max() - HIDDEN) < 0.05       # y sigue pendiente, con el peso de un tejado posible
    h[0], seen[0] = 16.0, True                              # lo descubre
    for _ in range(4):
        s.glimpse(np.array([20.0, 10.0, 8.0]), math.pi, None)
    assert s.Q[i, j] > 0.9
    s._center = np.array([45.0, 25.0])
    s._bayes = lambda p: (39.0, 25.0)                       # se para en la calle, pero quiere ver el tejado
    assert s.next_goal(street)[2] > 16.0 + ROOF_AGL_MIN


def test_search_goal_stays_below_the_ceiling():
    s = Searcher(AREA, "bayesiana", lambda x, y: 6.0, lambda o, p: np.ones(len(p), bool), ceiling=lambda p: 10.0)
    assert s.next_goal(np.array([20.0, 10.0, 3.0]))[2] < 9.0


def test_search_finds_pads_on_roofs_and_shelves():
    """Casos que agotaban los 300 s buscando por la calle o por los pasillos."""
    for seed, level in ((41063, "ciudad"), (41078, "almacen")):
        s = Simulation(profile="x650", level=level, seed=seed, search="bayesiana", goal_kind="azotea",
                       map_mode="desconocido")
        while not s.done:
            s.step(1.0)
        assert s.status == "success", (seed, s.status, s.cause, s.t)


def test_search_missions_find_and_land():
    for strategy, mm in (("barrido", "conocido"), ("fronteras", "desconocido"), ("bayesiana", "desconocido")):
        s = Simulation(profile="px4", level="mixto", seed=11, search=strategy, map_mode=mm)
        x0, x1, y0, y1 = s.area
        assert x0 <= s.world.goal[0] <= x1 and y0 <= s.world.goal[1] <= y1
        assert s.mission.pad_est is None                    # no sabe dónde está
        while not s.done:
            s.step(1.0)
        assert s.status == "success" and s.mission.found_t is not None, (strategy, s.status, s.cause)
        assert np.linalg.norm(s.searcher.detections[-1]["pos"][:2] - s.world.goal[:2]) < 2 * CELL


def test_moving_target_with_search_is_only_known_once_seen():
    """Carrera con búsqueda y objetivo en movimiento: el vehículo no emite su posición; el dron lo busca con la
    cámara y solo al verlo va a por él (antes la simulación quitaba la búsqueda y lo sabía desde el despegue)."""
    s = Simulation(profile="px4", mode="carrera", motion="rápido", search="bayesiana", seed=1, level="mixto")
    m = s.mission
    assert s.config["motion"] == "rápido" and m.camera_only
    s.step(3.0)
    assert m.phase == "búsqueda" and m.tracker.x is None      # buscando, sin saber dónde está
    while not s.done and m.found_t is None:
        s.step(0.5)
    assert m.found_t is not None and m.tracker.x is not None   # lo ha visto: ya lo sigue
    while not s.done:
        s.step(0.5)
    assert s.status == "success"


def test_strong_wind_aloft_makes_the_drone_search_lower():
    """A 23 m el viento lo arrastraba hasta salirse de la zona mientras insistía en subir a ese punto."""
    s = Simulation(profile="x650", level="ciudad", seed=3, search="bayesiana", map_mode="desconocido")
    m = s.mission
    m.phase = "búsqueda"
    p = np.array([45.0, 30.0, 23.0])
    m.search_goal = high = np.array([55.0, 30.0, 23.0])
    m.ext_acc = 1.0                                         # sin viento fuerte, no baja por no avanzar
    assert not any(m._wind_drop(t, p) for t in np.arange(0.0, 8.0, 0.5))
    m.ext_acc = 12.0
    assert any(m._wind_drop(t, p) for t in np.arange(8.0, 14.0, 0.5))
    assert m.search_goal is not high and m.search_goal[2] <= p[2] - 4.0
    assert m.search.next_goal(p)[2] <= p[2] - 4.0           # y no vuelve a subir durante un rato
