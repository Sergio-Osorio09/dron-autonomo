"""Los algoritmos de pilotaje elegibles (dron/pilots.py): cada uno completa una misión sencilla con sus parámetros."""
import pytest

from dron import pilots, tuning
from dron.sim import Simulation


@pytest.mark.parametrize("pilot", list(pilots.PILOTS))
def test_each_pilot_lands(pilot):
    s = Simulation(profile="px4", level="mixto", seed=5, pilot=pilot)
    while not s.done:
        s.step(1.0)
    assert s.status == "success", (pilot, s.status, s.cause)
    assert s.config["pilot"] == pilot


def test_navrl_sees_our_rangefinders_from_the_goal_direction():
    """NavRL (dron/navrl.py): sus 36 rayos empiezan en la dirección a la meta y giran a la izquierda, ven 4 m y la
    geovalla cuenta como obstáculo. Su demo deja vacía la primera columna (−10°) y repite las otras tres."""
    import math
    import numpy as np
    from dron import navrl
    from dron.sensors import ray_dirs
    yaw = 0.3
    u = np.array([0.0, 1.0])                                    # meta hacia +y (90°)
    rays = []
    for label, d in ray_dirs(yaw):
        ang = math.degrees(math.atan2(d[1], d[0]))
        rays.append({"label": label, "dir": d, "dist": 2.5 if abs(ang - 91.2) < 5.1 else 12.0})
    m = navrl.vista(np.array([50.0, 50.0, 2.0]), rays, u)
    assert m.shape == (36, 4)
    assert np.allclose(m[:, 0], 0.0)                            # columna de −10°: vacía
    # el obstáculo, delante (hacia la meta): cada casilla toma el más cercano de los dos telémetros vecinos, así que
    # el rayo de 87° cae en las de 90° y 80° (las nuestras están giradas con el dron)
    assert np.allclose(m[0, 1:], 4.0 - 2.5) and np.allclose(m[35, 1:], 4.0 - 2.5)
    assert np.allclose(m[1:35, 1:], 0.0)                        # nada más dentro de 4 m
    m = navrl.vista(np.array([50.0, 2.0, 2.0]), [dict(r, dist=12.0) for r in rays], u, arena=(100.0, 100.0))
    assert np.allclose(m[18, 1:], 4.0 - 2.0)                    # detrás (−y): la geovalla a 2 m
    assert np.allclose(m[9, 1:], 0.0)                           # a la izquierda (−x): lejos
    m = navrl.vista(np.array([50.0, 50.0, 2.0]), rays, u, escala=2.0)
    assert np.allclose(m[0, 1:], 4.0 - 2.5 / 2)                 # el mundo encogido a la mitad
    # lo que solo ve la cámara (un arbusto por debajo del plano de los telémetros) también cuenta
    arbusto = [{"label": "profundidad", "dir": (0.0, 1.0, 0.0), "dist": 1.5}]
    m = navrl.vista(np.array([50.0, 50.0, 2.0]), [dict(r, dist=12.0) for r in rays], u, sectores=arbusto)
    assert np.allclose(m[0, 1:], 4.0 - 1.5) and np.allclose(m[9:28, 1:], 0.0)


def test_retrained_navrl_flies_over_the_racks_and_comes_down_to_the_pad():
    """NavRL reentrenado (fase 3): sus pesos llevan su escala y su velocidad máxima, nunca pide más que ella, y en el
    almacén, donde el camino pasa por encima de las estanterías, baja a la plataforma (seguir la altura máxima del
    camino lo dejaba flotando encima de la meta)."""
    import numpy as np
    from dron import navrl
    W = navrl.pesos("navrl_x650.npz")
    assert float(W["escala"]) == 3.0 and 2.0 < float(W["vmax"]) <= 2.6
    a = navrl.accion(np.zeros((36, 4)), np.array([1, 0, 0, 5, 0, 0, 0, 0.0]), archivo="navrl_x650.npz")
    assert np.all(np.abs(a) <= float(W["vmax"])) and a[0] > 1.5             # sin obstáculos, deprisa hacia la meta
    s = Simulation(seed=3001, pilot="navrl_x650", level="almacen")
    while not s.done:
        s.step(0.1)
    assert s.status == "success"


def test_factory_pilot_uses_factory_params():
    s = Simulation(profile="mini", seed=1, pilot="fabrica")
    factory = tuning.params("mini", tuned=False)
    assert {k: s.mission.P[k] for k in factory} == factory
    assert all(s.mission.P[k] == v for k, v in pilots.RACE_DEFAULTS.items())   # aterrizando: sin nada entrenado
    assert s.ctrl.P is s.mission.P                     # Collision Prevention con los mismos parámetros
    assert not s.mission.sprint_on and not s.mission.confirm_in_flight


def test_unknown_pilot_is_rejected():
    with pytest.raises(ValueError):
        Simulation(seed=1, pilot="no-existe")


def test_ram_uses_the_thrust_of_the_four_motors_beyond_factory_limits():
    """Embestida (carrera, meta a la vista y pasillo libre): se inclina más que el límite de fábrica, sin pasar de
    lo que aún sostiene el peso, y va más rápido que la velocidad máxima de fábrica, hasta chocar con la meta."""
    import math
    from dron.sim import Simulation
    s = Simulation(profile="mini", mode="carrera", level="mixto", seed=2)
    tilt = speed = 0.0
    while not s.done:
        s.step(0.05)
        if s.mission.ram:
            tilt = max(tilt, math.degrees(s.drone.tilt))
            speed = max(speed, math.hypot(s.drone.v[0], s.drone.v[1]))
    p = s.prof
    assert s.status == "success"
    assert p.tilt_max_deg + 10 < tilt < math.degrees(math.acos(1.0 / p.twr)) + 3   # ~60°: más que 35°, sin caer
    assert speed > 1.15 * p.v_max                                                   # 16 → ~20 m/s


def test_guided_pilot_drops_a_search_point_inside_a_building():
    """Búsqueda con mapa desconocido: el punto elegido resultó estar dentro de un edificio. Los pilotos guiados no
    replanifican y se quedaban flotando sobre la azotea hasta agotar el tiempo; ahora lo descartan al descubrirlo."""
    s = Simulation(seed=26001, pilot="navrl_x650", search="bayesiana", map_mode="desconocido")
    while not s.done and s.t < 90.0:
        s.step(0.2)
    assert s.status == "success"
    assert s.mission.map_replans > 0 and s.mission.search.rejected
