# Dron autónomo: guía para agentes

Proyecto autocontenido en esta carpeta. No toques nada fuera de `dron-autonomo/`: la carpeta padre `Laya/` aloja
otros proyectos (`laya-2048`, `laya-drone`). Este proyecto NO usa Laya: son algoritmos clásicos de robótica como
los de drones reales. La única red neuronal que pilota es el EXPERIMENTO `navrl` (plan de IA, decidido por el
usuario el 20-12-2026) y su versión reentrenada `navrl_x650` (fase 3): no es el piloto por defecto y siempre lleva detrás Collision Prevention.

Lee primero `docs/CONTEXTO.md`, que tiene la arquitectura, los datos reales, las lecciones aprendidas y el plan de fases.
**En un chat nuevo, empieza por la última entrada de `docs/BITACORA.md`** (memoria del proyecto, sesión a sesión) y
la sección 6 de `docs/CONTEXTO.md`: estado actual, pendientes, qué partes del código conocen el mapa (lo que cambia en
la fase 2) y el plan de la fase 2. **Al terminar una sesión, añade una entrada arriba en `docs/BITACORA.md`**
(hecho, decidido y por qué, medido, pendiente, dónde). Lo que hacen otros grupos y sus fuentes: `docs/INVESTIGACION.md`.

## Reglas de trabajo

- Cada dato de un dron real va en `dron/params.py` con su fuente. Lo que no publica el fabricante se marca como ESTIMADO.
- El control y la misión usan SIEMPRE el estado estimado (`sim.est`), nunca el real (`sim.drone`). Con
  `map_mode="desconocido"`, tampoco el mundo: planifican sobre `sim.map` (dron/mapping.py). El estado real
  solo se usa para la física, los sensores y la evaluación.
- `dron/dynamics.py` es la única fuente de verdad de la física, y `dron/world.py` de la geometría. La física por
  defecto es la de 4 motores (`Multirotor6DOF`, con el autopiloto interno de PX4); `DRON_PHYSICS=simple` usa la de
  antes. Las ganancias de cada dron las ajusta el autotune (`dron/autotune.json`; `DRON_AUTOTUNE=0` sin él).
- El control de posición lleva **INDI en aceleración** por defecto (`dron/indi.py`: mide con el acelerómetro la fuerza
  que el modelo no explica, como viento o carga; `DRON_INDI=no` lo quita, `rate`/`ambos` prueban el de velocidad
  angular, no adoptado). Para compararlo de forma justa, `defects=True` (DRON_DEFECTS=1) da los defectos del dron real
  (motores, centro de gravedad, ruido de giróscopo y acelerómetro); `drop_at=t` suelta la carga útil en vuelo.
- Empuje y batería del X650 calibrados con el banco de T-Motor y Holybro (6,3 kg al 70 %): el empuje nominal es el de
  3,7 V/celda (`Profile.v_ref`) y con la batería llena da más; caída por `Profile.r_cell`. El control conoce el empuje
  que le deja la batería (`DRON_THR_VOLT`) y posado no se mueve en horizontal (`DRON_LANDED_LEVEL`). El límite de racha
  al despegar baja con la carga, con el empuje a tope y la batería a media carga (`params.gust_scale`,
  `DRON_GUST_SOC`; bitácora del 21-12-2026).
- Con viento, el dron se inclina más de los 45° de PX4 (hasta 55°, `DRON_WIND_TILT`; 0 lo quita) según la fuerza que mide el INDI y
  si le sobra empuje (`dron/control.py`; bitácora del 21-12-2026).
- En el almacén (sin GPS) la deriva del VIO se corrige encajando los ecos con el mapa conocido (`dron/localization.py`;
  `DRON_LOC=0` la quita). Sin camino en crucero, `Mission._plan_tight` prueba con menos margen (`DRON_TIGHT=0`).
  Los pilotos guiados (híbrido y neuronales) no replanifican: van a donde VEN la plataforma, no al destino del despegue
  (`DRON_PAD_GOAL`, `DRON_FLOOR_CAM`, `DRON_TIGHT_GUIDE`, `DRON_LOOK_STEEP`) y descartan los puntos de búsqueda tapados (`DRON_SEARCH_GOAL`; bitácora del 21-12-2026).
- Collision Prevention trata los rayos como paredes, salvo los PUNTOS sueltos (rayo frontal-superior, `DRON_CP_UP`, y la
  memoria de 2 s de lo visto cerca, `DRON_CP_MEM`), que solo cuentan si el dron los va a barrer (bitácora del 21-12-2026).
- En la carrera, la embestida (`mission.RAM`) desbloquea inclinación y velocidad con la meta a la vista (`DRON_RAM=0`
  la quita). Con búsqueda, un objetivo en movimiento solo se conoce por la cámara (`Mission.camera_only`).
- Búsqueda en tejados (`dron/search.py`, `DRON_SEARCH_ROOF=0` la quita): una columna cuya altura no conoce puede ser un tejado
  (`DRON_SEARCH_HIDDEN`, 0,3 ESTIMADO) y solo se descarta mirándola desde arriba; bajo techo busca justo debajo de él. Si el
  viento de altura no le deja avanzar, baja 6 m (`DRON_WIND_DROP`; 0 lo quita). El planificador vuela los tramos cortos con el
  tirón del dron (`DRON_SHORT_LEGS=0`: como antes, 1 m tardaba 20 s; bitácora del 21-12-2026).
- La web (`ui/`) solo dibuja; three.js se carga desde jsDelivr.
- Código y textos en español.
- Un solo dron por vuelo: el enjambre (varios drones, fase 5) queda para el futuro. Su código sigue, pero la interfaz
  no lo ofrece y sus pruebas solo corren con `DRON_SWARM=1` (también el servidor).
- Se entrena UN dron: el Holybro X650 (`params.TRAINING`, perfil `x650`, carga útil con `payload=`); los demás perfiles
  quedan para pruebas y comparaciones.
- Los algoritmos de pilotaje elegibles están en `dron/pilots.py` (clásico, fábrica, híbrido y el neuronal `navrl`);
  uno nuevo (p. ej. uno evolucionado con un algoritmo genético) se registra ahí y se compara con
  `bench.py ... pilot=<clave>`. `navrl` (`dron/navrl.py`) es la red ya entrenada de NavRL, en numpy (sin PyTorch);
  `DRON_NAVRL_ESCALA`, `DRON_NAVRL_LOOK` y `DRON_NAVRL_PESOS` prueban su escala, su punto de mira y otros pesos.
  `navrl_x650` es la misma red reentrenada con PPO en la GPU (`eval/entrena_navrl.py`, necesita PyTorch; el simulador no, sobre
  la réplica 2D `eval/entorno_navrl.py`); el árbitro es siempre `eval/bench.py`. Si cambias telémetros, Collision
  Prevention o la física del X650, la réplica hay que actualizarla a mano.
- Los parámetros de seguridad y velocidad salen de `dron/tuning.py` (ajustados por dron, también la aceleración y el
  tirón de misión). Si cambias control o planificación, compara también con `DRON_TUNED=0` (los de fábrica) en el
  banco de pruebas; `DRON_TUNING='{"x650": {...}}'` prueba otros valores sin tocar el código.
- Tras cambiar física, control, sensores o planificación: `python -m pytest -q` y las evaluaciones de abajo. Para
  decidir entre dos variantes, no fiarse de 3 vuelos: `eval/bench.py` con 30 semillas y mirar el intervalo de Wilson.

## Comandos

```bash
python -m pytest -q                                   # 87 tests (+2 del enjambre con DRON_SWARM=1), ~1 min
python server.py                                      # http://127.0.0.1:7873
python eval/eval_headless.py --flights 1 --jobs 10 --md eval/resultados.md          # fases 1, 2 y 4, ~5 min
python eval/eval_search.py --jobs 10 --md eval/resultados_busqueda.md               # fase 3, ~5 min
python eval/eval_search.py --profiles px4 --conditions 0 --maps conocido --drones 1,2,3 --flights 2 --jobs 6 --md eval/resultados_enjambre.md   # fase 5 (aparcada)
python eval/bench.py --n 30 profile=px4 mode=carrera motion=huye level=mixto          # banco de pruebas (fase 6)
python eval/tune.py --profile x650 --jobs 12 --out eval/ajuste_x650.json             # ajuste automático por dron, ~10 min
python eval/evolve.py --pilot hibrido --profile x650 --out eval/evo_hibrido_x650.json  # entrenamiento (CMA-ES; --opt ga: genético), ~1 h
python eval/apply_evolved.py                                                           # adopta solo lo validado (dron/entrenados.json)
python eval/train_all.py                                                               # clásico e híbrido en el X650, varias horas
python eval/maniobras.py --autotune                                                    # escalón, parada, círculo y giro (destreza)
python eval/autotune.py --profile x650 --jobs 4                                         # autotune de las ganancias del dron (~10 min)
python eval/bench.py --n 60 pilot=navrl_x650                                            # piloto neuronal reentrenado (cómo reentrenarlo: cabecera de eval/entrena_navrl.py)
python eval/indi.py --n 20 --jobs 10                                                   # INDI frente a PX4: estacionario con ráfagas, círculo, soltar carga, hélice (~2 min)
python eval/bench.py --n 30 defects=1 indi=no wind_speed=8 gusts=1                     # misión con defectos y viento (cambiar indi=acc para comparar)
```
