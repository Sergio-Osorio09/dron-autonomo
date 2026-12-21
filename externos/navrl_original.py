"""Demo simple-navigation de NavRL sin ventana: su propio código (agent, utils, env) y 20 semillas.
También compara, observación por observación, la acción del original con la de mi reescritura (navrl_puro.py).

Uso: python -I navrl_original.py <ruta a externos/navrl>
"""
import sys, os, random, math, warnings
warnings.filterwarnings("ignore")
RAIZ = sys.argv[1]
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RAIZ)
import numpy as np
import torch
import torchrl.data as _td               # torchrl 0.15 renombró las clases que usa agent.py
_td.CompositeSpec = _td.Composite
_td.UnboundedContinuousTensorSpec = _td.Unbounded
from utils import get_robot_state, get_ray_cast
from env import generate_obstacles_grid
from agent import Agent
sys.path.insert(0, AQUI)
sys.argv = [sys.argv[0], RAIZ]
import navrl_puro

dev = torch.device("cpu")
agent = Agent(device=dev)
puro = navrl_puro.NavRL().cargar(RAIZ + "/ckpts/navrl_checkpoint.pt").eval()


def vuelo(semilla, pasos=600, dt=0.1, comparar=False):
    random.seed(semilla); np.random.seed(semilla)
    obst = generate_obstacles_grid(7, -15, 15, 0.5, 1.0)
    pos, vel, goal = np.array([0.0, -18.0]), np.array([0.0, 0.0]), np.array([5.0, 18.0])
    target_dir = goal - pos
    dmin, dif = 99.0, 0.0
    for k in range(pasos):
        if np.linalg.norm(goal - pos) < 0.3:
            return True, k * dt, dmin, dif
        rs = get_robot_state(pos, goal, vel, target_dir, device=dev)
        lid, _, _ = get_ray_cast(pos, obst, max_range=4.0, hres_deg=10.0, vfov_angles_deg=[-10.0, 0.0, 10.0, 20.0],
                                 start_angle_deg=np.degrees(np.arctan2(target_dir[1], target_dir[0])), device=dev)
        dyn = torch.zeros((1, 1, 5, 10), dtype=torch.float, device=dev)
        td = torch.tensor(np.append(target_dir[:2], 0.0), dtype=torch.float, device=dev).unsqueeze(0).unsqueeze(0)
        v = agent.plan(rs, lid, dyn, td)
        if comparar:
            l2, e2, d2, (gx, gy, gz) = navrl_puro.observar(pos, vel, goal, target_dir, obst)
            with torch.no_grad():
                a = puro(l2, e2, d2)[0].numpy()
            dif = max(dif, float(np.abs((a[0] * gx + a[1] * gy + a[2] * gz)[:2] - v).max()))
        pos = pos + v * dt
        vel = v.copy()
        for ox, oy, r in obst:
            dmin = min(dmin, math.hypot(pos[0] - ox, pos[1] - oy) - r)
    return False, pasos * dt, dmin, dif


ok = 0
for s in range(20):
    llego, t, dmin, dif = vuelo(s, comparar=(s < 3))
    ok += llego
    extra = f", diferencia máx. con mi reescritura {dif:.2e} m/s" if s < 3 else ""
    print(f"semilla {s:2d}: {'llega' if llego else 'NO llega'} en {t:5.1f} s, dist. mín. {dmin:+.2f} m{extra}")
print(f"\noriginal: llega {ok}/20")
