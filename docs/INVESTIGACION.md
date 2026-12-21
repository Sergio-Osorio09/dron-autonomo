# Cómo lo hacen los profesionales (investigación del 20-12-2026)

Qué hacen los grupos punteros del mundo en control, planificación, exploración y búsqueda con drones, y qué nos
sirve para el proyecto (rescate con el Holybro X650 y el dron de interiores, `docs/PLAN_DESARROLLO.md`). Cada
idea lleva su fuente; lo que no está comprobado se dice.

## 1. Control: del NMPC al lazo interno INDI

**El estudio de referencia:** Sun, Romero, Foehn, Kaufmann y Scaramuzza (UZH, Robotics and Perception Group),
*A Comparative Study of Nonlinear MPC and Differential-Flatness-Based Control for Quadrotor Agile Flight*, IEEE
T-RO 2022 ([arXiv 2109.01365](https://arxiv.org/abs/2109.01365)). Compararon en vuelo real, hasta ~20 m/s:

- **NMPC** (control predictivo no lineal, optimiza a cada paso con el modelo del dron) frente a **DFBC** (control
  por planitud diferencial: de la trayectoria salen la aceleración, el tirón y las velocidades angulares que hacen
  falta, y se mandan como prealimentación; es lo que hicimos en el hito 18).
- Los dos llevan dentro un **lazo interno INDI** (inversión dinámica no lineal incremental): el INDI reduce el error
  de seguimiento en más de un 78 % a los dos.
- Con trayectorias **factibles** (que el dron puede volar), DFBC + INDI sigue igual de bien que NMPC + INDI y cuesta
  mucho menos cálculo. NMPC solo gana con trayectorias **no factibles** (pide más de lo que el dron da), porque
  reparte la saturación de los motores mirando al futuro.

**Qué es el INDI** (Smeur, Chu y de Croon, TU Delft, JGCD 2016; Tal y Karaman, MIT, T-CST 2021,
[arXiv 1809.04048](https://arxiv.org/abs/1809.04048)): en vez de confiar en un modelo del dron (inercias, arrastre,
viento, carga), **mide la aceleración angular** (derivada filtrada del giróscopo) y corrige *el incremento* de par
que falta:

    par_nuevo = par_actual(medido por las RPM de los motores) + J · (α_deseada − α_medida)

Todo lo que el modelo no sabe (ráfagas, carga descentrada, hélice dañada, arrastre) aparece en α_medida y se
compensa en el siguiente ciclo. Se puede hacer lo mismo un nivel más arriba con el acelerómetro (**INDI en
cascada**, Smeur et al. 2018, para rechazar ráfagas): la fuerza externa del viento se mide en lugar de modelarse.
Necesita: giróscopo a ≥ 500 Hz, filtro paso bajo igual en las dos señales (la medida y el par actual), y las RPM de
los motores (los ESC con telemetría DShot las dan) o, en su defecto, un modelo de primer orden del motor.

**En PX4 (dron real):** el lazo de velocidad angular de PX4 sigue siendo PID (docs de PX4,
[controller diagrams](https://docs.px4.io/main/en/flight_stack/controller_diagrams.html)); el INDI no está en la
rama principal, solo como ports de la comunidad ([foro PX4](https://discuss.px4.io/t/indi-controller-on-px4/36293)).
En Paparazzi (TU Delft) sí es el estándar. Variantes recientes: INDI sin sensor de RPM con una red que estima la
fuerza residual (LINDI, [arXiv 2503.09441](https://arxiv.org/abs/2503.09441)), estimación de α con EKF (tesis TU
Delft 2026) y ajuste H∞ con identificación en línea ([arXiv 2605.05483](https://arxiv.org/abs/2605.05483)).

**Qué nos sirve:**
- **No hacer NMPC.** Nuestras trayectorias son factibles (perfil de velocidad con los límites del dron, hito 19) y ya
  tenemos DFBC (hito 18). Según el estudio, NMPC no ganaría nada y costaría mucho cálculo.
- **Sí probar INDI** en `dynamics.Multirotor6DOF` como alternativa al PID de velocidad angular (y quizá en cascada en
  aceleración), comparado en el banco con 30-60 semillas. Ataca dos límites medidos del proyecto: el X650 con
  ráfagas fuertes (hito 20, hoy se resuelve no despegando) y la **carga útil desconocida** (un kit de rescate que se
  suelta cambia masa e inercia a media misión). Para que sea honesto, el simulador debe dar el giróscopo con ruido y
  retraso, y derivarlo con filtro, como en el dron real.
- Para el dron real: PX4 no lo trae. O se usa el PID de PX4 (lo seguro) o se porta el módulo; eso se decide tras
  medir en simulación cuánto gana.
- **Resultado (20-12-2026, `docs/HITOS.md` hito 24):** el INDI en aceleración se adopta por defecto (con ráfagas, el
  error en estacionario baja de 0,31 a 0,04 m y aterriza 2-3 veces más cerca); el de velocidad angular apenas aporta
  (solo el rumbo con una hélice dañada) y no se adopta.

## 2. Pilotos con redes neuronales pequeñas

- **MonoRace (TU Delft, MAVLab)** ganó la A2RL 2025 de Abu Dabi a todos los equipos autónomos y a tres excampeones
  humanos, con **una sola cámara** y hasta ~95-100 km/h. El control es una red pequeña (**G&CNet**, red de guiado y
  control) que corre **en la controladora de vuelo a 500 Hz** y manda directamente a los motores; la entrenaron
  primero por imitación y luego con aprendizaje por refuerzo, que la hizo más robusta
  ([arXiv 2601.15222](https://arxiv.org/abs/2601.15222), [MAVLab](https://mavlab.tudelft.nl/dronerace-defeating-champions/),
  [ESA](https://www.esa.int/Enabling_Support/Space_Engineering_Technology/From_ESA_lab_to_a_historic_drone_race_win)).
- **Swift (UZH, Nature 2023)**: el primero que ganó a campeones humanos, también con política entrenada por refuerzo.
- **Micro Neural Policies** ([arXiv 2610.08541](https://arxiv.org/abs/2610.08541), 2026): políticas de 0,5-7,5 kB
  para microcontroladores, evolucionadas con estrategias evolutivas y verificadas con *statistical model checking*;
  un cuatrimotor de 32 × 32 neuronas a 100 Hz consume ~1 mW. Sin confirmar dónde se publicó.
- **TinyMPC** ([arXiv 2310.16985](https://arxiv.org/abs/2310.16985), ICRA 2024): MPC que cabe en un microcontrolador
  (Crazyflie). Lo usan ya como lazo interno en drones pequeños sin GPS.

**"tAInyPilot":** no aparece en ninguna búsqueda (web, arXiv, GitHub). Puede ser un vídeo o canal reciente; los más
parecidos son los pilotos con redes diminutas de arriba. Si el usuario pasa el enlace, se analiza.

**Qué nos sirve:** por decisión del proyecto, las redes neuronales van **solo en la percepción**; el vuelo es
clásico (como los drones de rescate y de inspección reales, que necesitan explicar y certificar lo que hacen). Las
carreras sí las ganan hoy las redes. Si algún día se prueba, encaja como un piloto más en `dron/pilots.py`
comparado en `eval/bench.py`, y nuestra experiencia con CMA-ES (hitos 21-22) es justo la de Micro Neural Policies.

## 3. Navegación rápida y segura con LiDAR

- **SUPER (HKU MaRS Lab, Fu Zhang; Science Robotics, enero 2025,
  [GitHub](https://github.com/hku-mars/SUPER))**: > 20 m/s en entornos desconocidos con un LiDAR 3D ligero (detecta
  hasta ~70 m y cables de 2,5 mm). En cada replanificación genera **dos trayectorias**: una rápida por lo conocido
  y lo desconocido, y otra de respaldo solo por espacio libre ya visto. Frente a otros métodos, 35,9 veces menos
  fallos, más velocidad y la mitad de tiempo de planificación. Es la idea de FASTER (Tordesillas, MIT, T-RO 2021) que
  teníamos como mejora E.
- **Mapeo:** el estándar en LiDAR es FAST-LIO2 (mismo laboratorio, T-RO 2022), ya citado en el plan.

**Qué nos sirve:** para el dron de interiores (fase 4 del plan) la trayectoria de respaldo dentro de lo visto es
la forma segura de no ir lento por miedo a lo desconocido. Medimos que en el X650 en exteriores el alcance de los
sensores no era el límite (PLAN_MEJORAS), así que allí no es prioridad.

## 4. Exploración y búsqueda y rescate

- **DARPA SubT (2018-2021)** dejó el estándar de exploración de túneles, cuevas y edificios: planificador local +
  global en grafo (**GBPlanner**, NTNU/Nevada, equipo CERBERUS; [código](https://github.com/ntnu-arl/gbplanner_ros)).
  Su sucesor, **OmniPlanner** (NTNU, 2026, [arXiv 2603.04284](https://arxiv.org/abs/2603.04284)), unifica exploración
  e inspección para robots aéreos, terrestres y submarinos.
- **FUEL** (FAST Lab, Zhejiang, RA-L 2021): fronteras con recorrido global; ya lo usamos en la búsqueda (fase 3).
- **Revisiones de drones de rescate** (preprint jun. 2025, [preprints.org](https://www.preprints.org/manuscript/202506.0330);
  Drones, ene. 2026, [MDPI](https://www.mdpi.com/2504-446X/10/2/79)): las víctimas se detectan con cámara **térmica y
  visible**, con detectores de aprendizaje profundo a bordo y filtros de seguimiento; los límites son la batería, la
  normativa y la ética. Los enjambres autónomos encuentran antes en simulación, pero aún no hay pruebas de campo.

**Qué nos sirve:**
- Para edificios de varias plantas (fases 2-4 del plan), el esquema **local + global** de GBPlanner: explorar cerca
  con fronteras y, cuando no quedan, saltar por el grafo a la frontera lejana (escaleras, otra planta) y **volver a la
  salida con batería** por el mismo grafo.
- Añadir una **cámara térmica** al modelo de detección (fase 5): una persona caliente se ve de noche, con humo o
  entre escombros; la visible no. El hardware real (OAK-D) no es térmico: habría que añadir una (p. ej. tipo FLIR
  Lepton) en `docs/HARDWARE.md`.
- La confirmación con filtro M de N que ya tenemos (lección 3h) es lo mismo que hacen ("filtros de seguimiento").

## 5. Hugging Face y pilotos con IA (búsqueda del 20-12-2026, noche)

**Lo que hay en Hugging Face.** Mucha percepción y casi nada de pilotaje. Unos 1250 modelos con "drone" y 170 con
"uav"; casi todos son detectores y segmentadores de imagen aérea (YOLO, SegFormer, DETR) o modelos de lenguaje con
"drone" en el nombre. De pilotaje solo hay unas políticas de enjambre con aprendizaje por refuerzo de 2022
(andrewzhang505/quad-swarm-rl, del proyecto quad-swarm-rl de la USC) y trabajos de estudiantes, como
[claire-drone-residual-ppo](https://huggingface.co/capstone2026d17A/claire-drone-residual-ppo) (UCSD): una red PPO que
suma una corrección acotada al PID de un Iris en Isaac Sim (error 0,10 frente a 0,48 m con viento; solo simulado y con
una semilla). Los conjuntos de datos útiles para nosotros son de percepción (fase 5): DroneVehicle, Dronescapes,
imágenes térmicas. **Los grupos serios publican el pilotaje en arXiv y GitHub, no en Hugging Face** (allí solo están
las fichas de sus artículos).

**Lo serio, fuera de Hugging Face:**
- **RAPTOR** ([arXiv 2509.11481](https://arxiv.org/abs/2509.11481), NYU, 2025;
  [código](https://github.com/rl-tools/raptor)): una sola red diminuta (≈2000 parámetros, recurrente) que pilota
  cualquier cuatrimotor de 32 g a 2,4 kg sin reentrenar: destilada de 1000 "profesores" y adapta en milisegundos a un
  dron que no ha visto. Sustituye al lazo interno (lo que en nosotros hacen PX4 + INDI).
- **MonoRace** ([arXiv 2601.15222](https://arxiv.org/abs/2601.15222), TU Delft, campeón de A2RL 2025): una cámara y
  una IMU, hasta 28 m/s (100 km/h); ganó a las demás IA y a tres campeones humanos. Su controlador neuronal (G&CNet,
  PPO) está publicado con los pesos y el código C para el dron
  ([tudelft/optimal_quad_control_RL](https://github.com/tudelft/optimal_quad_control_RL)).
- **GustPilot** ([arXiv 2603.19966](https://arxiv.org/abs/2603.19966), 2026): una red decide la velocidad y un **INDI**
  la sigue: 94,7 % de éxito frente al 55 % con PID, con viento. Es nuestra arquitectura (planificador + INDI, hito 24),
  con una red en lugar del A*; confirma que el INDI era la apuesta correcta.
- **SUPER** ([HKU MaRS, Science Robotics 2025](https://github.com/hku-mars/SUPER)) y **FASTER** (MIT): cada
  replanificación saca dos trayectorias, una rápida que se mete en lo desconocido y otra de respaldo dentro de lo ya
  visto; si algo sale mal, sigue la de respaldo. Así no hace falta ir más lento de lo que dejan ver los sensores.

**Qué nos frena hoy** (X650 ajustado, 12 vuelos como en la interfaz, 18 s de media): crucero 69 % del tiempo a 4,2 m/s
de media (pide 4,8; máximo 7,7; tope 10,7); aterrizaje 18 %, despegue 7 %, aproximación 5 %. Es decir: **el control
no es el cuello de botella** (sigue lo que se le pide); lo son la trayectoria (tramos cortos y curvas) y las maniobras
verticales. Un piloto neuronal (RAPTOR, G&CNet) cambia el lazo interno: no nos haría más rápidos en la misión. Donde
sí ganan las redes es en la carrera, volando al límite de la física.

**Ideas para ir más rápido, por orden:**
1. **Aterrizaje y despegue (30 % del vuelo).** Bajar en diagonal mientras se acerca (como el picado de la carrera,
   `RACE_DIVE`) hasta 2-3 m sobre la plataforma y solo el final en vertical; despegar ya avanzando cuando no hay nada
   encima. Idea nuestra, con los límites reales de PX4 (MPC_Z_V_AUTO_DN, MPC_LAND_SPEED). 2-4 h.
2. **Trayectorias de tiempo mínimo** (MINCO/GCOPTER, Zhejiang, T-RO 2022, que usan EGO-Planner y SUPER; CPC de UZH):
   optimizar a la vez la forma y la velocidad, en lugar de A* → Chaikin → perfil de velocidad. Las curvas se trazan
   más abiertas y se frena menos. Es la fase 2 pendiente (B-splines). 1-2 días.
3. **Trayectoria de respaldo** (SUPER/FASTER): poder ir por encima del límite de los sensores en mapas densos. Medio
   día.
4. **Pilotos neuronales** (RAPTOR, G&CNet): solo como experimento en la carrera, comparados en `eval/bench.py`. Rompen
   la regla del proyecto (redes solo en percepción).

## 6. Resumen: qué haríamos y en qué orden

| Prioridad | Idea | De quién | Por qué para nosotros | Coste |
|---|---|---|---|---|
| 1 | **INDI** en el lazo de velocidad angular (y en cascada en aceleración) | TU Delft, MIT, UZH | ráfagas y carga útil desconocida: dos límites medidos del X650 | 3-5 h + banco |
| 2 | Exploración local + global con regreso por batería | NTNU (GBPlanner) | dron de interiores en edificios de varias plantas | dentro de la fase 4 |
| 3 | Cámara térmica en el modelo de detección | revisiones SAR 2025-26 | encontrar personas de noche, con humo o tapadas | 1-2 h (fase 5) |
| 4 | Trayectoria de respaldo en lo ya visto | HKU (SUPER), MIT (FASTER) | ir rápido en interiores sin arriesgar | 4-6 h |
| — | NMPC | UZH | no mejora a DFBC + INDI con trayectorias factibles | no hacer |
| — | Piloto neuronal (G&CNet) | TU Delft | gana carreras; el rescate pide vuelo clásico y explicable | solo como experimento |
| 5 | Aterrizar en diagonal y despegar avanzando | nuestro (sección 5) | aterrizar y despegar son el 30 % del vuelo | 2-4 h |
| 6 | Trayectorias de tiempo mínimo (MINCO) | Zhejiang, UZH | curvas más rápidas; es la fase 2 pendiente | 1-2 días |
