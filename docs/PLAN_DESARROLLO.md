# Plan de desarrollo: drones de búsqueda y rescate (Fenómeno del Niño, Perú)

Objetivo: dos drones autónomos que ayuden a encontrar personas en peligro tras un desastre natural (huaicos,
inundaciones, deslizamientos, viviendas dañadas), con algoritmos clásicos de robótica para volar y redes neuronales
solo para ver.

| Dron | Dónde | Qué hace |
|---|---|---|
| **Holybro X650** (el actual) | Exteriores | Barre la zona afectada, detecta e identifica personas y marca su posición GPS para los equipos de rescate |
| **Dron de inspección de interiores** (nuevo, ~30-40 cm con protector de hélices) | Edificios dañados, zonas peligrosas | Entra sin conocer el lugar, construye el mapa con un LiDAR mientras explora las zonas sin ver, busca personas y vuelve con el mapa y lo encontrado |

**Estado guardado:** todo lo desarrollado hasta el 30-09-2026 (física de 4 motores, pilotos entrenados, carrera,
embestida, persecución) queda en la etiqueta de git `v1-carrera-x650`. Lo que está en el código se mantiene; la
embestida sigue siendo solo de la misión de carrera y NO estará en las misiones de rescate.

## Reglas que cambian (se escribirán en CLAUDE.md al empezar cada fase)

- De un dron de entrenamiento a **dos**, cada uno con su misión (X650 en exteriores, el de interiores dentro).
- **Redes neuronales solo para la percepción** (detectar personas en imágenes); el vuelo, la planificación, el control
  y la anticolisión siguen siendo clásicos (como hacen los profesionales).
- Misiones de rescate **sin ningún modo de impacto**.

## Fases

Tiempos: trabajo en sesiones con Claude Code (incluye programar, medir con 60 semillas y documentar); el cálculo
largo (entrenamientos) va aparte y puede correr de noche. Para los entrenamientos: plan de energía de alto
rendimiento o `powercfg /powerthrottling disable /path <python.exe>` (si no, Windows los hace 4-5 veces más lentos).

| # | Fase | Qué se hace | Cómo se comprueba | Tiempo |
|---|---|---|---|---|
| 0 | Guardar | Etiqueta `v1-carrera-x650` | — | hecho |
| 1 | **Realismo físico (D)** | HECHO (hito 23): caída de tensión de la batería (autonomía del X650 ~25 min) y efecto suelo. Pendiente baja prioridad: empuje de hélices con la velocidad y arrastre de rotores (importan a alta velocidad) | tests, carreras y evaluación sin cambios | hecho |
| 2 | **Edificios de varias plantas** | Suelos y techos por planta, paredes con puertas y ventanas, escaleras, muebles; rejilla del planificador de 0,25 m en interiores; los 4 planos (hospital abandonado primero, luego la casa, el edificio y la casa de airsoft), citando a su autor (DICYCE) y sin elementos del juego | geometría contra el plano, el planificador encuentra caminos por puertas y escaleras, tests | 1-1,5 días |
| 3 | **Dron de interiores** | Perfil con datos reales de sus piezas (lo no publicado, ESTIMADO); LiDAR 3D (barrido vertical como un 360° real); vuelo sin GPS (odometría) | estacionario, maniobras, cabe por puertas | 2-3 h |
| 4 | **Exploración autónoma de interiores** | Fronteras en 3D (como FUEL, Zhou et al. 2021) hasta cubrir el edificio; subir y bajar escaleras; volver a la salida con batería suficiente; mapa 3D al terminar | % del edificio explorado y tiempo (60 semillas por mapa), sin choques, siempre vuelve | 0,5-1 día |
| 5 | **Detección de personas** | Personas (de pie, tumbadas, parcialmente tapadas) en los mundos; primero con el modelo de probabilidad actual (distancia, oclusión, falsas alarmas) y confirmación; cada persona encontrada, marcada en el mapa | % de personas encontradas, falsas alarmas, tiempo hasta encontrarlas | 2-3 h |
| 6 | **Misión del X650 en exteriores** | Entornos del Niño: cauce con huaico, zona inundada, ladera con deslizamiento, viviendas dañadas, con lluvia y viento; barrido de la zona y marcado de personas; informe con sus posiciones | % de personas encontradas y tiempo, con y sin lluvia y viento | 4-6 h |
| 7 | **Cámara + red neuronal** | El simulador genera imágenes simples (formas reconocibles, sin gráficos buenos) ya etiquetadas; se entrena un detector pequeño de personas en la RTX 4060 (instalar PyTorch con permiso; revisar la licencia de la librería); sustituye al modelo de probabilidad; exportable a la cámara OAK-D | precisión y falsas alarmas según la distancia, retraso, % de personas encontradas frente a la fase 5 | ~1 día |
| 8 | **Reentrenamiento** | CMA-ES con descarte temprano de candidatos malos y validación estadística; parámetros de exploración y de búsqueda de los dos drones | validación en semillas nuevas | ~3 h de cálculo (de noche) |
| 9 | **PX4 SITL + Gazebo** | Volar los mismos algoritmos contra el software real de PX4 (necesita Ubuntu/WSL2); paso previo obligatorio al dron real | misiones completas en SITL | 1-2 días |

**Total:** unos 5-7 días de sesiones de trabajo, más el cálculo nocturno de la fase 8.

## Después (dron real)

Montaje, vuelos de identificación y ajuste del modelo con los registros ULog de PX4; registro de los drones ante el
MTC/DGAC; coordinación con INDECI / bomberos para operar en emergencias.

## Referencias

- Exploración: Yamauchi (1997), fronteras; Zhou et al., FUEL (RA-L 2021); DARPA SubT Challenge (2018-2021).
- Mapeo con LiDAR: lista Awesome-LiDAR-Mapping (https://github.com/hwan0806/Awesome-LiDAR-Mapping); FAST-LIO2
  (Xu et al., T-RO 2022) para el dron real.
- Planos de los edificios: DICYCE (mapas del juego Bodycam), usados como guía de distribución, con cita.
