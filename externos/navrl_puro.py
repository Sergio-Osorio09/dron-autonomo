"""Red de NavRL reescrita en PyTorch puro (sin torchrl/tensordict/einops) y probada en su entorno 2D de juguete.

Uso: python -I navrl_puro.py <ruta a externos/navrl>
"""
import sys, math, random, time
import numpy as np
import torch
import torch.nn as nn

RAIZ = sys.argv[1]
sys.path.insert(0, RAIZ)          # solo para env.py (generador de obstáculos, numpy puro)
from env import generate_obstacles_grid  # noqa: E402


def mlp(dims):
    capas = []
    for a, b in zip(dims[:-1], dims[1:]):
        capas += [nn.Linear(a, b), nn.LeakyReLU(), nn.LayerNorm(b)]
    return nn.Sequential(*capas)


class NavRL(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 4, [5, 3], padding=[2, 1]), nn.ELU(),
            nn.Conv2d(4, 16, [5, 3], stride=[2, 1], padding=[2, 1]), nn.ELU(),
            nn.Conv2d(16, 16, [5, 3], stride=[2, 2], padding=[2, 1]), nn.ELU(),
            nn.Flatten(), nn.Linear(288, 128), nn.LayerNorm(128))
        self.dyn = nn.Sequential(nn.Flatten(), mlp([50, 128, 64]))
        self.tronco = mlp([200, 256, 256])
        self.alfa = nn.Linear(256, 3)
        self.beta = nn.Linear(256, 3)

    def forward(self, lidar, estado, dyn):
        # CatTensors de torchrl ordena las claves: el orden real es rayos, obstáculos móviles, estado
        f = torch.cat([self.cnn(lidar), self.dyn(dyn), estado], -1)
        f = self.tronco(f)
        a = 1 + nn.functional.softplus(self.alfa(f))
        b = 1 + nn.functional.softplus(self.beta(f))
        return 4 * a / (a + b) - 2          # media de la Beta escalada a ±2 m/s (marco de la meta)

    def cargar(self, ruta):
        sd = torch.load(ruta, map_location="cpu", weights_only=True)
        m = {"cnn": "feature_extractor.module.0.module.", "dyn": "feature_extractor.module.1.module.",
             "tronco": "feature_extractor.module.3.module.", "alfa": "actor.module.0.module.alpha_layer.",
             "beta": "actor.module.0.module.beta_layer."}
        nuevo = {}
        for k in self.state_dict():
            pre, resto = k.split(".", 1)
            if pre == "dyn":                       # Flatten ocupa el índice 0; el MLP es el 1
                resto = resto.split(".", 1)[1]
                clave = m[pre] + "1." + resto
            else:
                clave = m[pre] + resto
            nuevo[k] = sd[clave]
        self.load_state_dict(nuevo)
        return self


def marco(d):
    gx = np.array([d[0], d[1], 0.0]); gx /= np.linalg.norm(gx)
    gy = np.cross([0, 0, 1.0], gx); gy /= np.linalg.norm(gy)
    return gx, gy, np.cross(gx, gy)


def observar(pos, vel, meta, dir_meta, obst, alcance=4.0):
    gx, gy, gz = marco(dir_meta)
    r = np.array([meta[0] - pos[0], meta[1] - pos[1], 0.0])
    dist = np.linalg.norm(r)
    rn = r / max(dist, 1e-6)
    v3 = np.array([vel[0], vel[1], 0.0])
    estado = [rn @ gx, rn @ gy, rn @ gz, dist, 0.0, v3 @ gx, v3 @ gy, v3 @ gz]
    ang0 = math.atan2(dir_meta[1], dir_meta[0])
    rango = np.full((36, 4), alcance)
    for h in range(36):
        a = ang0 + math.radians(10 * h)
        dx, dy = math.cos(a), math.sin(a)
        dmin = alcance
        for ox, oy, rr in obst:
            cx, cy = ox - pos[0], oy - pos[1]
            p = cx * dx + cy * dy
            if p < 0 or p > alcance:
                continue
            if math.hypot(ox - (pos[0] + p * dx), oy - (pos[1] + p * dy)) <= rr:
                dmin = min(dmin, max(p - rr, 0.0))
        rango[h, 1:4] = dmin
    lidar = alcance - np.maximum(rango, 0.1)
    t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)
    return t(lidar)[None, None], t(estado)[None], torch.zeros(1, 1, 5, 10), (gx, gy, gz)


def vuelo(red, semilla, dt=0.1, pasos=600):
    random.seed(semilla); np.random.seed(semilla)
    obst = generate_obstacles_grid(7, -15, 15, 0.5, 1.0)
    pos, vel, meta = np.array([0.0, -18.0]), np.zeros(2), np.array([5.0, 18.0])
    dir_meta = meta - pos
    dmin_obst = 99.0
    for k in range(pasos):
        if np.linalg.norm(meta - pos) < 0.3:
            return True, k * dt, dmin_obst
        lidar, est, dyn, (gx, gy, gz) = observar(pos, vel, meta, dir_meta, obst)
        with torch.no_grad():
            a = red(lidar, est, dyn)[0].numpy()
        v = (a[0] * gx + a[1] * gy + a[2] * gz)[:2]
        pos = pos + v * dt
        vel = v
        for ox, oy, rr in obst:
            dmin_obst = min(dmin_obst, math.hypot(pos[0] - ox, pos[1] - oy) - rr)
    return False, pasos * dt, dmin_obst


if __name__ == "__main__":
    red = NavRL().cargar(RAIZ + "/ckpts/navrl_checkpoint.pt").eval()
    print("parámetros:", sum(p.numel() for p in red.parameters()))
    t0 = time.time()
    ok, tiempos, choques = 0, [], 0
    for s in range(20):
        llego, t, dmin = vuelo(red, s)
        ok += llego; choques += dmin < 0; tiempos.append(t)
        print(f"semilla {s:2d}: {'llega' if llego else 'NO llega'} en {t:5.1f} s, distancia mínima a obstáculo {dmin:+.2f} m")
    n_inf = 0
    x = (torch.zeros(1, 1, 36, 4), torch.zeros(1, 8), torch.zeros(1, 1, 5, 10))
    t1 = time.time()
    with torch.no_grad():
        for _ in range(1000):
            red(*x)
    print(f"\nllega {ok}/20, choques {choques}/20, tiempo medio {np.mean(tiempos):.1f} s para ~36 m "
          f"(velocidad media {36.3/np.mean(tiempos):.2f} m/s)")
    print(f"inferencia: {(time.time()-t1):.3f} ms por decisión en CPU (1000 llamadas)")
