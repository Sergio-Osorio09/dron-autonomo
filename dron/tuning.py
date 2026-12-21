"""Parámetros de seguridad y velocidad, POR DRON (como en PX4, donde cada aparato se ajusta por separado).

  cp_acc      fracción de la aceleración con la que frena Collision Prevention
  cp_margin   metros de seguridad de Collision Prevention, además del radio
  cp_react    segundos de reacción (el margen crece con la velocidad HACIA el obstáculo)
  margin      holgura mínima del planificador
  sigma_k     cuántas σ de incertidumbre de posición se suman a esa holgura
  sense       metros que se descuentan al alcance de los sensores para la velocidad máxima
  cruise      factor sobre la velocidad de crucero del perfil
  m_acc       misión (no carrera): factor sobre la aceleración con la que planifica y frena (MPC_ACC_HOR), sin pasar
              de MPC_ACC_HOR_MAX (acc_max). También la usan el límite de los sensores y Collision Prevention, para que
              los tres frenen igual (como en PX4, donde todos leen MPC_ACC_HOR)
  m_jerk      misión: factor sobre el tirón del perfil (MPC_JERK_AUTO), sin pasar de MPC_JERK_MAX (8 m/s³)
  ram_clear   carrera: metros de holgura por lado, además de los del planificador, que tiene que tener el pasillo hasta
              la meta para EMBESTIR (mission.RAM: inclinación y velocidad desbloqueadas)

FACTORY son los valores prudentes elegidos a mano en las fases 1-6. TUNED, los que encontró `eval/tune.py` para cada
dron en mapas densos y con viento (y validados en semillas nuevas); ver la lección correspondiente en CONTEXTO.md.
DRON_TUNED=0 en el entorno vuelve a los de fábrica (para comparar).
"""
import json
import os

FACTORY = {"cp_acc": 0.5, "cp_margin": 0.8, "cp_react": 0.3, "margin": 0.6, "sigma_k": 2.0, "sense": 1.0,
           "cruise": 1.0, "ram_clear": 1.5, "m_acc": 1.0, "m_jerk": 1.0}
# eval/tune.py (25-09-2026): 32 configuraciones × 24 vuelos por dron en bosque de densidad máxima, almacén normal y
# estrecho, ciudad densa, mixto con mapa desconocido y viento de 8 m/s con ráfagas; validado en 60 vuelos con
# semillas nuevas: Mini 28,9 → 24,7 s, PX4 36,7 → 33,7 s, Matrice 27,4 → 22,7 s, sin perder éxito ni añadir choques.
# Lo que aprende: frenar más fuerte (90 % en vez de 50 %), menos margen de reacción y de seguridad, más crucero.
# ram_clear (26-09-2026, eval/bench.py, 60 semillas por caso, carrera): con 0 m el Mini gana un 10 % (9,6 → 8,6 s) y
# el PX4 un 7,5 % (10,7 → 9,9 s) sin ningún choque; el Matrice (6,5 kg, motores lentos) chocaba en 3 de 60 carreras
# en el bosque denso y 1 de 60 en el mixto sin ganar tiempo: necesita pasillos anchos (1,5 m, como la de fábrica)
TUNED = {
    "mini":    {"cp_acc": 0.9, "cp_margin": 0.41, "cp_react": 0.10, "margin": 0.45, "sigma_k": 1.75, "sense": 1.15,
                "cruise": 1.6, "ram_clear": 0.0},
    "px4":     {"cp_acc": 0.89, "cp_margin": 0.47, "cp_react": 0.20, "margin": 0.47, "sigma_k": 1.34, "sense": 1.62,
                "cruise": 1.43, "ram_clear": 0.0},
    "matrice": {"cp_acc": 0.9, "cp_margin": 0.40, "cp_react": 0.10, "margin": 0.51, "sigma_k": 2.0, "sense": 1.47,
                "cruise": 1.8, "ram_clear": 1.5},
    # eval/tune.py (20-12-2026, eval/ajuste_x650.json): el X650 no se había ajustado nunca (iba con los de fábrica: crucero a
    # 5 m/s de un dron de 12). 36 configuraciones × 24 vuelos en los mismos escenarios, con la aceleración y el tirón de
    # la misión (m_acc, m_jerk); validado en 60 vuelos con semillas nuevas: 32,9 → 26,3 s (−20 %), mismo éxito (83 %)
    # y 0 choques (confirmado en eval/bench.py, ver más abajo y el hito 25). Crucero 5 → 10,7 m/s, acelera y
    # frena a 4,65 m/s² (MPC_ACC_HOR_MAX: 5) en vez de 3, tirón 6,4 m/s³. Solo con el crucero (sin m_acc ni m_jerk) se
    # quedaba en 28,9 s: el dron pedía 10 m/s pero en tramos de 50 m acelerar y frenar no le dejaba pasar de 4
    # Los márgenes del planificador se quedan en los de fábrica (0,6 m + 2σ): con los del ajuste (0,53 + 1,8σ) chocaba
    # 1 vez más en el almacén estrecho y 1 con los defectos del dron real (error de posición de 0,5 m), a 1-4 m/s, en
    # pasillos; con los de fábrica, 60 semillas por caso: los mismos choques que con los de fábrica y el mismo tiempo
    "x650":    {"cp_acc": 0.698, "cp_margin": 0.543, "cp_react": 0.322, "margin": 0.6, "sigma_k": 2.0,
                "sense": 0.627, "cruise": 2.134, "m_acc": 1.551, "m_jerk": 1.593},
}
# eval/tune.py pone aquí la configuración que está probando ({"*": {...}} o por perfil); DRON_TUNING='{"x650": {...}}'
# en el entorno hace lo mismo desde fuera (para comparar variantes con eval/bench.py)
OVERRIDE = json.loads(os.environ.get("DRON_TUNING", "{}"))


def params(profile_key: str, tuned=None) -> dict:
    """Parámetros del dron. `tuned`: True/False los fuerza (el piloto "PX4 de fábrica" pide False); None, según
    DRON_TUNED."""
    p = dict(FACTORY)
    if tuned is None:
        tuned = os.environ.get("DRON_TUNED", "1") != "0"
    if tuned:
        p.update(TUNED.get(profile_key, {}))
    p.update(OVERRIDE.get("*", {}))
    p.update(OVERRIDE.get(profile_key, {}))
    return p
