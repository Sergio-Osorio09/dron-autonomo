"""INDI (dron/indi.py): filtro, defectos del dron real, INDI en aceleración y en velocidad angular, carga que se suelta."""
import math

import numpy as np

from dron import indi
from dron.params import G
from dron.sim import Simulation
from eval.indi import s_drop, s_hover, s_prop


def test_lowpass_passes_constant_and_cuts_noise():
    f = indi.LowPass2(4.0, 0.005)
    rng = np.random.default_rng(0)
    out = [f((1.0 + rng.normal(0, 0.5), 0.0, 0.0))[0] for _ in range(2000)]
    assert abs(np.mean(out[1000:]) - 1.0) < 0.05          # deja pasar lo lento
    assert np.std(out[1000:]) < 0.15                        # y quita casi todo el ruido (0,5 → ~0,1)


def test_accel_indi_measures_external_force():
    """En estacionario, con un empuje lateral desconocido de 1 m/s², la perturbación medida es esa."""
    a = indi.AccelINDI(0.005)
    for _ in range(600):
        d = a.update((1.0, 0.0, 0.0), (0.0, 0.0, G))
    assert abs(d[0] - 1.0) < 0.02 and abs(d[1]) < 0.02 and abs(d[2]) < 0.02


def test_defects_are_reproducible_and_bounded():
    a, b = indi.make_defects(3), indi.make_defects(3)
    assert a == b
    assert all(abs(e - 1.0) <= indi.MOTOR_TOL for e in a["eff"])
    assert math.hypot(*a["cg"]) <= indi.CG_MAX


def test_accel_indi_holds_position_in_gusts():
    """Estacionario con viento de 8 m/s y ráfagas, con los defectos del dron real: el INDI en aceleración se
    mantiene mucho más cerca del punto que el control de PX4 solo (medido con 20 semillas: 0,31 → 0,04 m)."""
    base, ind = s_hover("no", 1001, 8.0, 1), s_hover("acc", 1001, 8.0, 1)
    assert not base["choque"] and not ind["choque"]
    assert ind["rms"] < 0.5 * base["rms"]


def test_payload_drop_is_absorbed():
    """Se sueltan 2 kg en estacionario: el dron sube menos con el INDI que con el estimador de PX4 solo."""
    base, ind = s_drop("no", 1002, 0.0, 0), s_drop("acc", 1002, 0.0, 0)
    assert not base["choque"] and not ind["choque"]
    assert ind["sube"] < base["sube"] and base["sube"] < 1.5


def test_rate_indi_flies_and_holds_heading_after_propeller_damage():
    """INDI en velocidad angular: despega (posado no acumula) y con una hélice dañada mantiene el rumbo."""
    r = s_prop("rate", 1003, 0.0, 0)
    assert not r["choque"] and r["rumbo_max"] < 0.5 and r["max"] < 0.2


def test_mission_with_indi_defects_and_drop():
    s = Simulation(seed=1000, indi="acc", defects=True, payload=1.5, drop_at=8.0)
    while not s.done:
        s.step(0.5)
    assert s.status == "success" and s.dropped
    assert abs(s.drone.m_ctrl - s.drone.prof.mass) < 0.15 * s.drone.prof.mass   # el estimador aprendió la masa


def test_indi_options_are_checked():
    for kw in (dict(indi="xyz"), dict(drop_at=5.0)):
        try:
            Simulation(seed=1, **kw)
        except ValueError:
            continue
        raise AssertionError("debería rechazar %r" % kw)
