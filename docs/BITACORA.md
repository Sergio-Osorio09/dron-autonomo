# Bitácora del proyecto

Memoria del proyecto, sesión a sesión: qué se hizo, qué se decidió y por qué, qué se midió y qué quedó pendiente.
Es para el usuario y para cualquier agente que retome el trabajo.

**Cómo usarla**
- **Al empezar una sesión:** leer la última entrada (la de arriba) y, si hace falta más, la sección 6 de
  `docs/CONTEXTO.md`.
- **Al terminar una sesión** (o tras un cambio importante): añadir una entrada **arriba**, con fecha, en este formato:
  `Hecho` · `Decidido` (con el porqué) · `Medido` · `Pendiente` · `Dónde` (archivos, commits, documentos).
  Breve: el detalle va en `docs/HITOS.md` (física, control, entrenamiento), `docs/CONTEXTO.md` (lecciones) o
  `docs/INVESTIGACION.md` (fuentes externas).
- Fechas en formato AAAA-MM-DD. Lo que se dice "medido" tiene su comando o su tabla detrás.

**Documentos del proyecto:** `CONTEXTO.md` (arquitectura, lecciones, estado) · `PLAN_DESARROLLO.md` (plan de
rescate, fases 0-9) · `PLAN_MEJORAS.md` (velocidad del X650) · `HITOS.md` (bitácora detallada de física y
entrenamiento) · `ENTRENAMIENTO.md` · `HARDWARE.md` (piezas) · `INVESTIGACION.md` (qué hacen otros grupos).

---

## 2026-12-21 (10) · Búsqueda en azoteas y estanterías; tramos cortos y viento en altura

**Hecho:**
- **Tejados** (`dron/search.py`, `DRON_SEARCH_ROOF`): el dron daba por mirada una columna de altura desconocida (la suponía suelo) y no volvía.
  Ahora puede ser un tejado (probabilidad `HIDDEN` 0,3, ESTIMADO) y solo se descarta mirándola desde arriba. El punto de paso queda
  sobre lo más alto de alrededor de la zona que quiere ver. Las detecciones a más de 5 m de la zona de búsqueda no se persiguen.
- **Bajo techo** (`mapping.ceiling`, sacado del mapa del dron): el punto queda 1,6 m por debajo del techo y justo encima de lo que quiere ver.
- **Tramos cortos** (`planning.jerk_floor`, `DRON_SHORT_LEGS`): fallo de fondo. El suavizado del perfil aplastaba los tramos de menos de ~4 m:
  desde parado, 1 m tardaba 20 s y 1,6 m, 29 s; ahora 1,5 y 1,9 s. Afectaba a todas las misiones; en la búsqueda, a cada paso.
- **Viento en altura** (`Mission._wind_drop`, `DRON_WIND_DROP`): con 10 m/s abajo hay 14 a 23 m, y el dron no avanza ni inclinado a 55°. Lo
  arrastraba a 0,4 m/s hasta el borde (ya pasaba; buscando más alto, más). Si en 4 s no se acerca 1 m, baja 6 m y sigue desde ahí.

**Medido** (emparejado, código de antes → de ahora, X650, 836 vuelos por versión; llegan 780 → 814, choques 4 → 5):

| Caso | Llegan | Choques | Tiempo (los que llegan en ambos) |
|---|---|---|---|
| Azotea o estantería, semillas 42000 (96) | 79 → 93 | 0 → 1 | 88,4 → 46,0 s |
| Ídem, 46000 (60) | 55 → 58 | 0 → 0 | 86,6 → 46,1 s |
| Búsqueda en suelo / cima (60 + 60) | 59 → 60 / 58 → 59 | 0 → 0 / 1 → 0 | 46,4 → 43,1 / 53,2 → 40,3 s |
| Azotea con barrido / fronteras (40 + 40) | 31 → 32 / 33 → 38 | 0 → 1 / 0 → 0 | 75,9 → 66,1 / 86,4 → 42,3 s |
| Azotea, mapa conocido / navrl_x650 / DRON_TUNED=0 (40 c.u.) | 37 → 39 / 34 → 39 / 36 → 39 | 1 → 0 / 1 → 0 / 1 → 1 | 87 → 40 / 54 → 36 / 102 → 54 s |
| Sin búsqueda: ciudad, bosque, almacén, carrera, mapa conocido (60 c.u.) | 300 → 299 | 0 → 1 | 1-5 % más rápido |
| Objetivo que huye (60) | 58 → 58 | 0 → 1 | 70,1 → 53,4 s |

Las semillas 42000, 43000, 44000 y 47000 sirvieron también para encontrar y arreglar los arrastres por viento; las 46000 solo se miraron
antes de ampliar la bajada al tramo hacia la plataforma. El choque del bosque (48014, rama a 3,9 s de salir): por si era el arranque más
vivo, 400 vuelos más por versión (bosque extremo y mixto denso, 50000-50199): 0 choques con y sin el cambio.

**Pendiente:**
- El **barrido** apenas mejora (32 de 40): recorre franjas fijas y no usa la creencia sobre tejados.
- En el **almacén con mapa desconocido** la posición deriva 5-6 m en 4 min (el encaje con el mapa solo funciona con mapa conocido): causa del choque
  42009 y de los atascos más largos que quedan.
- **Viento de 12-14 m/s arriba:** si la azotea está a esa altura, puede que no llegue (46048, 44028): es el límite del dron.
- `eval/entorno_navrl.py` no cambia: no se han tocado telémetros, Collision Prevention ni física.
- Sigue el orden de la entrada 9 desde el punto (2): batería real y vuelta a casa.

**Dónde:** `dron/search.py`, `mapping.py`, `mission.py`, `planning.py`, `sim.py`; 5 pruebas nuevas (87).

## 2026-12-21 (9) · Análisis general: 420 vuelos con todo mezclado al azar

**Hecho:** sin cambios en el código. 420 vuelos del clásico (semillas 40000-40419, mapa desconocido) con nivel, terreno,
densidad, lluvia, búsqueda, ruido, carga (0, 1, 2 kg), viento dentro del límite de despegue, defectos y, en la mitad, un dron
distinto del modelo (empuje ±15 %, arrastre 0,7-1,5, retardos hasta 1,5). Y los 210 primeros otra vez, saliendo con media batería.

**Medido:**
- Batería llena: llegan 407 de 420 (97 %), 3 choques, 10 sin acabar. Por vuelo (medianas): 30 s, 76 m y 6 Wh de 222.
- Sin búsqueda 212 de 214. Con búsqueda: suelo 72 de 73, cima 64 de 65, **azotea 59 de 68**.
- **Causa de los 4 atascos en ciudad:** `search._z` pone el punto a 8 m sobre la superficie de ese punto. El dron baja a la calle y
  busca a ~8 m con la azotea a 15-21 m: pasa 90-200 s a menos de 8 m en horizontal, pero por debajo del tejado. En el almacén
  (3 más) la meta está sobre una estantería de 6 m y él vuela 2 m por encima: ve una franja muy estrecha (sin confirmar).
- **Media batería** (llegan, llena → media, mismos vuelos): sin carga 93 → 92 de 101; 1 kg 52 → 49 de 52; **2 kg 53 → 33 de 57**, casi
  todos con poco viento. El límite de viento de la entrada 8 no protege de esto: es falta de empuje, no viento.

**Dudas sobre la entrada 8** (a revisar antes de fiarse de la carga a media batería): «70 % de acelerador» se leyó como 70 % del EMPUJE, y
Holybro no lo aclara; el dato de T-Motor salió del resumen de una búsqueda web, sin abrir la tabla; y la tensión en línea recta
es algo pesimista a media carga.

**Pendiente, por orden propuesto:** (1) buscar por encima de las azoteas; (2) curva real de la LiPo, vuelta a casa por batería y no
despegar si no puede acabar; (3) misión de rescate del X650 (`PLAN_DESARROLLO.md`, fases 5-6): zona grande, varias personas, volver;
(4) PX4 SITL antes de comprar el dron. Pasar este banco al azar a `eval/`: los de siempre ya no distinguen (40 de 40).

## 2026-12-21 (8) · Empuje y batería del X650 calibrados; límite de viento según la carga

**Causa:** con carga, el X650 fallaba incluso con viento flojo (2 kg: 7 de 20 con 4 m/s; 2,5 kg no despegaba). El modelo
daba el empuje nominal (8,4 kg, ESTIMADO) a 4,2 V/celda y le restaba una caída de 12 mΩ por celda: a tope solo daba el 75 %,
y 6,15 kg pedían el 98 % del empuje. Holybro: despega con 6,3 kg al 70 %.

**Hecho:**
- Empuje del banco de T-Motor (MN4014 330KV, hélice 15×5, 22,2 V: 1,92 kg por motor) → 7,7 kg a 3,7 V/celda
  (`Profile.v_ref`); con la batería llena da más (empuje ∝ V²); 4 mΩ por celda (`Profile.r_cell`, ESTIMADO: LiPo 6S
  10000 mAh 25C y cableado). Ahora 6,3 kg piden el 70 % con la batería llena (prueba nueva). Solo cambia el X650: mini, px4
  y Matrice dan las mismas maniobras que antes.
- El control conoce el empuje que le deja la batería (`DRON_THR_VOLT`, como el estimador de empuje de PX4) y posado no
  se mueve en horizontal (`DRON_LANDED_LEVEL`, como el detector de aterrizaje de PX4).
- Límite de racha al despegar según la carga (`Simulation.gust_limit`, `params.gust_scale`): el viento que aguanta va con
  √ de la aceleración horizontal que le queda, guardando un 10 % de empuje vertical, con el empuje A TOPE y la batería a
  media carga (`dynamics.max_twr`, `DRON_GUST_SOC`). 13 m/s sin carga; 0,5 kg 12,2; 1 kg 10,9; 1,5 kg 9,6; 2 kg 8,0;
  2,5 kg 5,2; 2,65 kg solo en calma. Si no despega, lo dice con la carga. 2 pruebas nuevas (82 en total, pasan).

**Decidido:** el límite con la batería a media carga, no llena: los vuelos del simulador duran ~20 s con la batería llena,
pero una misión real tiene que aguantar también al final. Los dos arreglos del control se quedan (imitan a PX4); con
20 vuelos su efecto no es concluyente (2,5 kg y 12 m/s: 12 llegan con ellos, 8 sin el de la batería, 13 sin el de posado).

**Medido** (clásico; colinas y mapa desconocido, 20 semillas por casilla, sin comprobación de viento):

| carga, batería llena | 4 m/s | 8 m/s | 12 m/s | rachas 12,8 m/s |
|---|---|---|---|---|
| 2 kg, antes → ahora | 7 → 20 llegan | 6 → 20 | 1 (11 choques) → 16-20 | 2 (5 choques) → 20 |
| 2,5 kg, antes → ahora | 0 → 19 | 0 → 17-20 | 0 → 12-15 (4-6 choques) | — → 19 (1 choque) |

- Bancos de siempre (40 semillas, mismas que con el código anterior): base, red, carrera, viento 12, defectos, 1 kg,
  almacén, búsqueda y `DRON_TUNED=0`, iguales (40 de 40, 39 de 40 la carrera); 2 kg con 6 m/s, 20 → 40 de 40.
- A media carga choca más: 2 kg con 10 m/s, 11 de 20; 2,5 kg con 9, 11 de 20; justo bajo el límite nuevo, 2-5 choques de
  20 con cada carga, como sin carga con 12 m/s en este escenario (3 de 20; con el código anterior y la batería llena, 2).
- INDI frente a PX4 (`eval/indi.py`): las mismas conclusiones. Maniobras del X650 sin carga: iguales (lo limita la
  inclinación, no el empuje), así que la réplica de entrenamiento de la red sigue valiendo.

**Pendiente:**
- Con 2,5 kg y la batería a media carga no termina la misión ni sin viento (3 de 20; le queda 1,12 veces su peso a
  tope): falta una comprobación de autonomía con carga (volver antes, o no despegar con esa carga y esa batería).
- La tensión en reposo baja en línea recta con la carga (4,2 → 3,3 V); una LiPo real es más plana a media carga.
- En colinas con mapa desconocido y 12 m/s, ~10 % de choques contra obstáculos nada más despegar (semillas 33000, 33009),
  ya con el código anterior.

**Dónde:** `dron/params.py` (X650, `v_ref`, `r_cell`, `gust_scale`), `dron/dynamics.py` (`_battery_factor`, `max_twr`),
`dron/control.py`, `dron/sim.py`, `tests/test_dynamics6.py`.

## 2026-12-21 (7) · Viento de cara de 12 m/s: inclinación contra el viento

**Causa:** no era del piloto. El límite de 45° (`MPC_TILTMAX_AIR`, un parámetro de PX4) da en el modelo 12 m/s respecto al AIRE:
con 12 m/s de cara, los dos pilotos iban a 45° y avanzaban a 0 hasta agotar el tiempo.

**Hecho:** `PositionController.update` amplía el límite justo en la fuerza del viento que mide el INDI, hasta 55° y solo si sobra
un 25 % de empuje (`DRON_WIND_TILT`, 0 lo quita; `DRON_WIND_TILT_MIN`). Sin INDI no actúa. 1 prueba nueva (80 en total, pasan).

**Medido** (semillas nuevas, desde la 29000, mismos vuelos; llegan, antes → ahora; entre paréntesis los choques):

| escenario | clásico | navrl_x650 |
|---|---|---|
| viento 12 | 106 (6) → 117 (2) de 120, −3,4 s | 96 (8) → 114 (0) de 120, −5,5 s |
| viento 12, ciudad densa | 30 (3) → 34 (0) de 40 | 28 (4) → 33 (0) de 40 |
| viento 12, carrera | 34 (2) → 38 (1) de 40 | 33 (2) → 37 (0) de 40 |
| viento 12, carga de 1 kg | 30 (5) → 29 (7) de 40 | 25 (8) → 24 (8) de 40 |
| viento 12, carga de 2,5 kg | 0 → 0 de 40 (agota el tiempo) | no probado |
| viento 10 | 60 → 60 de 60, −1,9 s | 56 (1) → 60 (0) de 60, −1,3 s |
| viento 8 con rachas; con defectos; interfaz | todos llegan, −0,1 a −0,4 s | todos llegan, +0,1 a −0,3 s |
| persecución, viento 8 | 27 (3) → 29 (1) de 30 | 24 (2) → 25 (2) de 30 |

- Híbrido, viento 12: 49 (5) → 59 (1) de 60. En calma y en el almacén, los mismos tiempos. PX4, Mini y Matrice con viento: 40 de 40.
- Con `DRON_TUNED=0` y viento 12 (30 semillas): clásico 25 → 29, red 24 → 28.
- Red y clásico con viento 12, ya sin diferencia significativa: 114 y 117 de 120 (p = 0,38).

**Probado y descartado:** tope de 60° (igual que 55°) y subir de 6 a 10 o 14 m/s² la fuerza medida que acepta el INDI (igual).

**Decidido:** se queda por defecto. El piloto por defecto no se cambia: lo decide el usuario.

**Pendiente:**
- **La carga no cuenta en la comprobación de viento del despegue** (`gust_max` es 13 m/s con cualquier peso): con 12 m/s y 2,5 kg
  despega y no llega nunca; con 1 kg falla uno de cada tres vuelos. El límite debería bajar con el empuje que sobra.
- El arrastre del X650 sale de sus 12 m/s de `v_max`, que es un límite de software de PX4 y no una medida: puede que el dron real
  aguante mejor el viento. Cambiarlo obliga a repetir el ajuste, el autotune y el entrenamiento de la red.
- Sobre las azoteas el modelo acelera el aire un 25 % (15-16 m/s): ahí tampoco bastan 55°. Son los atascos que quedan (se vio
  en las semillas de ajuste, desde la 26000).

## 2026-12-21 (6) · Pilotos guiados: atascos en búsqueda

**Causa** (los 8 vuelos sin acabar del duelo): el punto que la búsqueda mandaba visitar estaba DENTRO de un edificio que el dron
aún no conocía al elegirlo. El clásico lo descarta al descubrirlo; los guiados no replanifican y se quedaban sobre la azotea.

**Hecho:** `Mission.reference` descarta ese punto también con los pilotos guiados y pide otro (`DRON_SEARCH_GOAL=0` lo quita).
1 prueba nueva en `tests/test_pilots.py` (79 en total, pasan).

**Medido** (semillas nuevas, desde la 28000, mapa desconocido; llegan, antes → ahora):

| escenario | piloto | llegan | tiempo, mismos vuelos |
|---|---|---|---|
| bayesiana | navrl_x650 | 117 → 120 de 120 | −1,1 s |
| carrera con búsqueda | navrl_x650 | 117 → 120 de 120 | −2,0 s |
| fronteras, ciudad densa | navrl_x650 | 56 → 60 de 60 | −27,7 s |
| barrido | navrl_x650 | 59 → 60 de 60 | −9,6 s |
| bayesiana | híbrido | 60 → 60 de 60 | −1,7 s |
| persecución (huye) | navrl_x650 | 56 → 56 de 60 (gana 1, pierde 1; choques 1 → 1) | no concluyente |

- En las cuatro búsquedas de `navrl_x650`: 349 → 360 de 360, sin choques y sin perder ningún vuelo. Sin búsqueda, vuelos idénticos.

**Pendiente** para que la red pueda ser el piloto por defecto: el viento de cara de 12 m/s (ver la entrada 5).

## 2026-12-21 (5) · Duelo: `navrl_x650` contra el clásico

**Hecho:** los dos pilotos con las mismas 60 semillas (desde la 25000) en 24 escenarios, 2.880 vuelos, código `744f047`; y 720
vuelos más (desde la 26000) en viento de 12 m/s y búsqueda, donde 60 no bastaban. GIF de una persecución en el README.
Se repite con `eval/bench.py --n 60 --seed 25000 pilot=<piloto> ...`.

**Medido** (llegan de 60, clásico / red; entre paréntesis los choques; tiempo de la red respecto al clásico, mismos vuelos):

| escenario | llegan | tiempo de la red |
|---|---|---|
| almacén 2,4 m desconocido / conocido | 60 / 58 · 60 / 59 | −11,9 s · −1,1 s |
| almacén 3,6 m desconocido / conocido | 59 / 59 · 59 / 59 | −4,5 s · −3,2 s |
| mixto, bosque, ciudad, interfaz | 60 / 60 los cuatro | −1,2 a −2,1 s |
| viento 8 con rachas, lluvia moderada y fuerte, ruido alto, defectos | 60 / 60 los cinco | −1,0 a −2,6 s |
| carga de 1 kg | 60 / 60 | igual |
| viento constante de 12 m/s | 52 (4) / 46 (4) | no concluyente |
| carrera mixto · bosque desconocido | 60 / 60 · 59 (1) / 60 | +0,8 s · no concluyente |
| persecución (huye) | 56 (1) / 57 (1) | no concluyente |
| búsqueda bayesiana · carrera con búsqueda | 60 / 58 · 60 / 59 | −2,2 s · no concluyente |
| PX4, Matrice y Mini en interfaz | 60 / 60 los tres | −3,6 · −0,6 · −2,1 s |
| Matrice, almacén desconocido | 58 (1) / 60 | no concluyente |

- X650 aterrizando (14 escenarios, sin el viento de 12): llegan 838 y 835 de 840, sin choques, y la red tarda un 11 % menos
  (IC 95 %: 9-13 %). Al aire libre suele pasar más lejos de los obstáculos (interfaz: mediana 1,82 m frente a 1,26).
- **Viento de 12 m/s:** la red es peor (120 semillas nuevas: 109 y 96, p = 0,001; choques 4 y 8). Con el viento de cara, los dos
  pueden quedarse clavados sin avanzar aunque pidan 3-6 m/s; el límite de despegue del X650 son 13 m/s.
- **Búsqueda:** con todas las semillas, el clásico llega en 360 de 360 y la red en 352: 8 vuelos sin acabar, ninguno choca.

**Decidido (propuesta):** el clásico sigue por defecto. La red gana en velocidad y empata en fiabilidad en lo normal, pero falla
más justo en lo que un piloto por defecto tiene que aguantar (viento fuerte y búsqueda), y sus decisiones no se explican.

**Pendiente** para volver a plantearlo:
- (RESUELTO, entrada 6) Búsqueda: en los 2 vuelos seguidos (25029 y 25048) la red se queda flotando sobre una azotea con el punto de paso ~7 m más
  abajo. Es del camino guiado, no de la red: como los atascos de la entrada 3.
- (RESUELTO, entrada 7) Viento de cara fuerte: los dos pilotos se quedan sin avanzar, más la red.
- El generador puede poner la plataforma pegada a un pilar (semilla 25001 del almacén: 0,56 m, y el dron necesita 1,06): los dos
  pilotos se quedan encima sin aterrizar.

## 2026-12-21 (4) · Roces con las estanterías: Collision Prevention

**Causa** (11 choques del almacén seguidos uno a uno). NO era perder altura al inclinarse, como decía la entrada
anterior, sino dos fallos de Collision Prevention:
- **El techo empujaba al dron hacia abajo.** El rayo frontal-superior (35°) ve el techo al avanzar; tratado como una pared
  perpendicular al rayo, frenaba también en vertical y lo hundía hasta la altura de las estanterías. Las 16 227 órdenes de
  bajar sin pedirlo (24 vuelos) venían de ese rayo; sin él, el hundimiento mediano pasa de 0,89 a 0,39 m.
- **Olvidaba lo que acababa de ver.** Un borde al lado y 0-0,5 m por debajo a menudo no lo ve nadie en ese instante (el
  anillo pasa por encima, la cámara frontal mira a otro lado, la inferior abarca 45°). En los 11, algún sensor lo había visto.

**Hecho** (para todos los pilotos y drones):
- `DRON_CP_UP` (`dron/control.py`): ese rayo es un PUNTO, no una pared: solo cuenta si el dron lo va a barrer.
- `DRON_CP_MEM` (`dron/sim.py`, `_recent_points`): memoria de 2 s de los puntos vistos a menos de 5 m, llevados con la
  velocidad estimada (sin saltos de posición), con radio + 0,2 m. No se usa en carrera ni persecución (el objetivo se mueve
  y la meta está cerca del suelo). `DRON_CP_MEM=0` la quita.
- 2 pruebas nuevas en `tests/test_physics.py` (78 en total, pasan).

**Medido** (60 semillas nuevas por casilla, desde la 21000; llegan y choques, antes → ahora; tiempo en los mismos vuelos):

| almacén | clásico | navrl_x650 | híbrido |
|---|---|---|---|
| 2,4 m, desconocido | 57 → 58 (2 → 2), −4,1 s (no concluyente) | 58 → 58 (1 → 0), −6,2 s | 29 → 44 (20 → 4), −7,8 s |
| 3,6 m, desconocido | 58 → 60 (2 → 0), −1,6 s | 60 → 60, −3,2 s | 55 → 59 (5 → 1), −8,3 s |
| 2,4 m, conocido | 59 → 60 (1 → 0), −7,5 s | 60 → 60, −5,4 s | 45 → 53 (9 → 0), −8,6 s |
| 3,6 m, conocido | 60 → 60, −5,2 s | 60 → 60, −5,1 s | 60 → 60, −5,7 s |

- Matrice, almacén: 57 → 59 y 58 → 60 (choques 3 → 0 y 2 → 0). `DRON_TUNED=0`, estrecho desconocido: 51 → 54 (1 → 0).
- Fuera del almacén no empeora nada: bosque, interfaz, ciudad, carrera, persecución y búsqueda (54 de 54 combinaciones al
  100 % antes y ahora). Bosque: clásico y red, 59 → 60 los dos (1 → 0).
- En las 30 comparaciones, choques 48 → 7.

**Pendiente:**
- Los 2 choques del clásico en el estrecho desconocido (semillas 21049 y 21053): los rayos oblicuos, tratados como paredes, lo
  desvían de lado (se piden 0,4 m/s y salen 3,3 hacia el otro) y lo meten contra la estantería contraria.
- El híbrido se encalla en el pasillo de al lado (12 de 60): choca menos, pero ahí sigue sin ser fiable.
- La réplica de entrenamiento (`eval/entorno_navrl.py`) no tiene estos cambios: actualizarla antes de reentrenar.

## 2026-12-21 (3) · Atascos de los pilotos guiados en el pasillo estrecho

**Hecho** (`dron/mission.py`, `dron/sim.py`; pilotos guiados: híbrido, `navrl` y `navrl_x650`). Causas vistas siguiendo
los vuelos uno a uno, cada una con su interruptor:
- **Destino viejo** (`DRON_PAD_GOAL`): iban al final de la trayectoria calculada al despegar aunque la cámara ya hubiera
  situado la plataforma; con ~1 m de deriva ese punto caía sobre la estantería. Ahora van a donde la ven, como el clásico.
- **Suelo fantasma** (`DRON_FLOOR_CAM`): encima de la plataforma, con 5,5 m libres medidos, no bajaban: la altura mínima
  salía del mapa propio, corrido por la deriva. Parados o bajando en vertical, manda lo que se mide debajo.
- **Margen** (`DRON_TIGHT_GUIDE`): sin camino, prueban con menos margen y a 1,5 m/s, como `_plan_tight`. Corrige la
  entrada anterior: se descartó porque, con el destino mal puesto, no podía ayudar.
- **Mira demasiado larga** (`DRON_LOOK_STEEP`): con 6 m (`navrl_x650`), más que lo que hay que bajar al pasillo, la mira
  pasaba ya por el fondo y el dron iba y venía sin entrar. En tramos empinados, 4 m.
- 2 pruebas nuevas en `tests/test_localization.py` (76 en total, pasan).

**Medido** (X650, 60 semillas nuevas por casilla; éxito y choques, antes → ahora). `navrl_x650` con la semilla 17000; los
demás, con la 15000 (el cuarto arreglo no les afecta: su mira ya es de 4 m):

| escenario | navrl_x650 | híbrido | NavRL ×3 |
|---|---|---|---|
| almacén 2,4 m, desconocido | 37 → 59 (0 → 1) | 21 → 34 (18 → 20) | 45 → 60 (0 → 0) |
| almacén 3,6 m, desconocido | 55 → 59 (0 → 0) | 52 → 55 (6 → 5) | – |
| almacén 2,4 m, conocido | 59 → 60 (0 → 0) | 43 → 43 (6 → 7) | – |
| almacén 3,6 m, conocido | 59 → 59 (0 → 0) | 57 → 58 (3 → 2) | – |
| bosque máx. | 59 → 60 (1 → 0) | 58 → 58 (2 → 2) | – |
| interfaz / ciudad | 60 → 60 los dos | 60 → 60 los dos | – |

- `navrl_x650` no pierde ningún vuelo que antes llegara; el híbrido pierde 4 y gana 21.
- El clásico no cambia (56/60 en el estrecho desconocido, vuelos idénticos). `DRON_TUNED=0`, red, estrecho desconocido: 58/60.

**Descartado:** darle al híbrido el control de altura de la red (choques 5 → 10 de 30 con mapa conocido).

**Lección:** un arreglo que "no ayuda" puede estar tapado por otro fallo más gordo: hay que volver a probarlo después.

**Pendiente:** el híbrido en pasillos de 2,4 m (20 choques de 60): los campos de potencial lo empujan contra la
estantería de enfrente; no se arregla con parches. (La causa que sigue era incorrecta: ver la entrada 4.) Roces por encima de las estanterías: al inclinarse mucho pierde ~0,5 m
y la A* solo le deja 0,6 m (semilla 9013, `navrl_x650`).

## 2026-12-21 (2) · Localización en el almacén

**Hecho:**
- `dron/localization.py`: con el mapa conocido, los ecos de los telémetros y de las cámaras de profundidad se encajan con
  él y corrigen la deriva del VIO (x, y, z y rumbo), como la corrección map→odom de AMCL o Hector SLAM: Gauss-Newton
  sobre el campo de distancias, escrito como un filtro de Kalman. `DRON_LOC=0` la quita. ~20 % más de cálculo.
- El VIO simulado tiene ahora también error de rumbo (1° + 0,1°/√m, ESTIMADO), que solo afecta al localizador: sin él,
  el encaje era más fácil que en la realidad.
- `Mission._plan_tight`: tras 2 s sin camino en crucero, planifica con menos margen (0,3 / 0,1 / −0,1 m) y a 1,5 m/s.
  `DRON_TIGHT=0` lo quita.
- `tests/test_localization.py` (5 pruebas; 74 en total, pasan).

**Medido** (X650, almacén, 60 semillas nuevas, semilla 12000; éxito y choques, antes → ahora):

| piloto | conocido, 2,4 m | conocido, 3,6 m | desconocido, 2,4 m | desconocido, 3,6 m |
|---|---|---|---|---|
| clásico | 55 → 58 (choques 1 → 2) | 57 → 59 (1 → 0) | 37 → 56 (4 → 4) | 59 → 59 |
| navrl_x650 | 43 → 59 (0 → 0) | 59 → 59 | 30 → 30 (2 → 2) | 56 → 56 (2 → 2) |
| híbrido | 42 → 47 (10 → 6) | 52 → 58 (4 → 1) | 21 → 21 (23 → 23) | 45 → 45 (13 → 13) |

- Vuelos que llegaban y ya no: 1 el clásico, 1 la red, 7 el híbrido (gana 12), todos en el conocido de 2,4 m.
- Carrera en el estrecho: 51 → 60/60. Matrice (40 vuelos, conocido estrecho): 33 → 37, choques 7 → 3. `DRON_TUNED=0`,
  estrecho: 60/60.
- Error lateral (a través del pasillo), percentil 95: 0,08 m; a lo largo, 0,2-0,3 m; el VIO solo, 0,9 m. Error/sigma
  p95 entre 1,1 y 2,1 (lo ideal, 2): el filtro no se cree más preciso de lo que es.
- Fuera del almacén, vuelos idénticos (clásico en interfaz y bosque, híbrido en bosque).

**Lección:** eran dos fallos distintos con el mismo síntoma. Con mapa conocido, la deriva. Con mapa desconocido, NO: la
plataforma estaba bien situada (la cámara la había visto en 5 de 9 atascos), pero con celdas de 1 m un pasillo de 2,4 m
no deja los 0,6 m de margen y el planificador no encontraba camino. Quitar la deriva en simulación ya daba la pista:
sin ella, el desconocido solo subía de 17 a 24 de 30.

**Descartado:** encajar los ecos con el mapa que construye el propio dron (solo −25 % de deriva, y vuelos más lentos);
planificar con menos margen también en el camino de los pilotos guiados (`_guide_point`): híbrido 10 → 10 y red 18 → 16 de 30.

**Pendiente:** por qué se atascan la red (28 de 60) y el híbrido con mapa desconocido en el pasillo estrecho: no es el
margen del A*; los choques del clásico ahí (4 de 60, los mismos que antes); celdas más finas cerca del dron.

**Dónde:** `dron/localization.py`, `dron/sim.py` (`_localize`), `dron/mission.py` (`_plan_tight`), `dron/sensors.py`.

## 2026-12-21 · Fase 3: NavRL reentrenado para el X650 (piloto `navrl_x650`)

**Hecho:**
- `eval/entorno_navrl.py`: réplica reducida de nuestro simulador en la GPU (2D, 8.192 X650 a la vez, mundos de
  `dron/world.py` con semillas propias, telémetros, errores de posición, Collision Prevention y la respuesta del dron
  identificada en la física de 4 motores). Sin Linux ni Aerial Gym.
- `eval/entrena_navrl.py`: PPO desde los pesos de NavRL con escala 3 (la receta completa, en su cabecera; ~25 min).
- Piloto `navrl_x650` (`dron/modelos/navrl_x650.npz`): ve 12 m, pide hasta 7,8 m/s por eje y mira 6 m por delante.
  `DRON_NAVRL_PESOS` prueba otros pesos con el piloto `navrl`.
- Protecciones en la misión para los dos pilotos neuronales (`Mission._navrl`), sacadas de ver los choques uno a uno:
  - Tramos empinados: más despacio en horizontal (se metía en la estantería mientras bajaba; `DRON_NAVRL_STEEP`).
  - La red recibe también los sectores de la cámara de profundidad (arbustos por debajo del plano de los telémetros),
    gira hacia la meta ya en el despegue y no pasa de 2 m/s hacia donde la cámara no mira (`DRON_NAVRL_CAM`).
  - Altura: la más alta del camino hasta el punto de mira, subir pronto y bajar tarde (`DRON_NAVRL_ALT`).
  - Frenada final con la aceleración de misión (`DRON_NAVRL_AMIS`): sin efecto medible.

**Medido** (X650, 60 semillas nuevas, semilla 8000, no usadas para decidir nada; tiempo medio de los éxitos, éxito
entre paréntesis si no es 60/60). NavRL ×3 lleva las mismas protecciones:

| escenario | clásico | híbrido | NavRL ×3 | reentrenado |
|---|---|---|---|---|
| interfaz | 19,0 s | 17,0 s | 19,0 s | 17,4 s |
| viento 8 + ráfagas | 17,3 s | 16,5 s | 18,3 s | 16,5 s |
| bosque máx. | 27,3 s | 23,3 s (58) | 24,5 s | 24,0 s |
| ciudad | 19,6 s | 17,7 s | 19,4 s | 18,3 s |
| defectos | 19,8 s | 18,0 s | 19,7 s | 18,7 s |
| carrera | 12,0 s | 11,0 s | 13,4 s | 12,0 s |
| almacén | 32,1 s | 27,4 s (55) | 26,9 s (59) | 28,3 s (59) |
| almacén estrecho | 34,8 s (55) | 32,1 s (36) | 28,8 s (45) | 29,8 s (47) |
| **éxito / choques (de 480)** | 475 / 0 | 449 / 18 | 464 / 0 | 466 / 0 |

- Frente al clásico, vuelo a vuelo: −4 a −12 % de tiempo, menos en la carrera (igual). Sin choques los dos, pero llega
  menos en el almacén estrecho (47 frente a 55; los intervalos de Wilson se solapan: 66-86 % y 81-96 %).
- Frente a NavRL ×3 (mismas protecciones): −5 a −11 % en interfaz, viento, ciudad, defectos y carrera; igual en el
  bosque; +4-5 % (más lento) en los almacenes.
- Lo que cuestan las protecciones (NavRL ×3 sin ellas en las mismas semillas, 467/480 y tampoco chocó): 1-2 s por vuelo
  en el bosque, el almacén y el estrecho, y 0,3-0,7 s en el resto. Se quedan por las semillas de validación (3000): con
  los mismos pesos, seguir la altura del camino quitó 3 choques de 60 en el almacén, y la cámara y el giro, 3 de 60 en
  el bosque (con la altura volvió 1). Son pocos choques: la mejora es probable, no segura.
- Con `DRON_TUNED=0`: interfaz 60/60 (19,8 s), bosque 59/60 (30,0 s), sin choques.
- La réplica frente al simulador: rayos, p95 3 cm; Collision Prevention, 0,18 m/s de media; respuesta del dron, 0,18 m/s
  RMS. En 2D el avance pasó de 3,84 a 4,29 m/s, pero esa evaluación daba ~0 % de choques: no ve los de altura.
- Clásico (bosque) e híbrido (almacén) dan los mismos vuelos que antes de los cambios. 69 pruebas pasan.

**Decidido:** se queda como experimento; el piloto por defecto sigue siendo el clásico (más fiable en lo estrecho). El
techo de velocidad no es la red: con sensores de 12 m, Collision Prevention no deja sostener más de ~7,2 m/s.

**Lección:** los choques que quedaban eran de la misión en 3D (altura, cámara), no de la red. Los vuelos perdidos
en el almacén que se han mirado (no los 13 de la prueba final) son por la localización: la posición (VIO) se va 0,8-1,3 m y el dron cree estar sobre la
plataforma cuando está sobre una estantería, o el A* no encuentra camino. Le pasa también al clásico.

**Pendiente:** localización respecto al mapa en el almacén (encajar los telémetros con lo ya visto), para todos los
pilotos; probar las mismas protecciones de altura en el híbrido (18 choques de 480).

**Dónde:** `eval/entorno_navrl.py`, `eval/entrena_navrl.py`, `dron/navrl.py`, `dron/mission.py` (`_navrl`,
`_guide_point`), `dron/pilots.py`, `tests/test_pilots.py`.

## 2026-12-20 (noche, 4) · Fase 2: NavRL pilota en nuestro simulador

**Hecho:**
- Piloto nuevo `navrl` (`dron/pilots.py`, `dron/navrl.py`, `Mission._navrl`), como el híbrido: el A* marca un punto de
  mira 4 m por delante y la red de NavRL decide la velocidad horizontal con nuestros 36 telémetros (remuestreados en la
  dirección de la meta) y la geovalla como obstáculo. Altura, frenada al final del tramo y Collision Prevention, los de
  la misión.
- La red corre en numpy (`modelos/navrl.npz`, ~0,4 ms por decisión; `python -m dron.navrl` la regenera desde
  `navrl.pt`): con PyTorch, cada proceso del banco cargaba ~2 GB de CUDA y con 12 se agotaba la memoria virtual (falló
  la carga de su DLL). Coincide con la versión PyTorch (3e-6 m/s).
- `DRON_NAVRL_ESCALA` (experimento): le enseña el mundo encogido y multiplica su respuesta; con 3 ve 12 m (nuestro
  alcance) y vuela hasta 6 m/s. `DRON_NAVRL_LOOK`: punto de mira.
- Prueba nueva de su vista en `tests/test_pilots.py` (67 pruebas pasan).

**Medido** (X650, 60 semillas, semilla 4000; tiempo medio de los éxitos, éxito entre paréntesis si no es 60/60):

| escenario | clásico | híbrido | NavRL ×1 | NavRL ×3 |
|---|---|---|---|---|
| interfaz | 18,4 s | 16,7 s | 35,0 s | 17,8 s (59) |
| viento 8 + ráfagas | 17,6 s | 17,0 s | 34,8 s | 18,2 s |
| bosque máx. | 27,2 s | 22,7 s (57) | 36,7 s (59) | 23,4 s |
| ciudad | 20,2 s | 18,2 s | 35,9 s | 19,1 s |
| defectos | 19,1 s | 17,7 s | 35,5 s | 18,9 s (59) |
| carrera | 11,6 s | 10,7 s | 28,2 s | 12,7 s |
| almacén | 31,8 s (59) | 26,9 s (57) | 48,9 s (58) | 25,8 s (57) |
| almacén estrecho | 33,8 s (56) | 32,2 s (39) | 50,8 s (55) | 28,0 s (47) |

**Decidido:** la red ajena funciona sin reentrenar: con escala 1 es tan segura como el clásico, pero va al doble de
tiempo (su límite de 2 m/s). Con escala 3 iguala al clásico en tiempo y es más segura que el híbrido en lo estrecho
(78 % frente a 65 % en el almacén estrecho; bosque 60/60 frente a 57/60), pero choca más que el clásico (8 en el
almacén estrecho). No se adopta. Es la base para la fase 3: reentrenarla para el X650, con más alcance y más velocidad.

**Pendiente:** fase 3 (reentrenamiento con PPO; antes, decidir el simulador de entrenamiento); probar `look` y escala
2; ver los choques de NavRL ×3 (semilla 4048 en interfaz y defectos).

## 2026-12-20 (noche, 3) · Partir de un modelo ya hecho: NavRL funciona en nuestro equipo

**Hecho:**
- El usuario planteó crear un modelo de IA propio que tome decisiones y, después, partir de uno ya hecho. El candidato
  elegido es NavRL (Carnegie Mellon, RA-L 2025, licencia MIT): decide la velocidad a pedir entre obstáculos, el mismo
  nivel que nuestro planificador, sin tocar PX4 ni el INDI.
- Descargada solo su carpeta `quick-demos` (760 KB, commit `3725bcc`) en `externos/navrl/`. El repositorio completo
  (~226 MB) no se clona en Windows: un archivo lleva ":" en el nombre.
- Instalados torchrl 0.15.0, tensordict 0.15.7 y einops 0.8.2 (PyTorch 2.11 sin cambios). torchrl 0.15 renombró
  `CompositeSpec` y `UnboundedContinuousTensorSpec`: el script los apoda sin tocar el código descargado.
- `externos/navrl_puro.py`: la red reescrita en PyTorch puro, sin torchrl. `externos/navrl_original.py`: su demo sin
  ventana, que compara con la reescritura.

**Medido** (su mundo 2D de cilindros, 36 m, 20 semillas): el original llega 20/20, sin choques, en 19,3 s (1,9 m/s).
La reescritura coincide con el original (diferencia máxima 6e-7 m/s) y decide en 0,26 ms en CPU. La red tiene 177.000
parámetros.

**Lección:** `CatTensors` de torchrl ordena las entradas. El orden real es rayos, obstáculos móviles y estado, no el
que se lee en `ppo.py`. Con el orden escrito, la red solo llegaba en 2 de 20.

**Decidido:** NavRL aporta la receta (red, entradas, PPO), no velocidad. Su salida está limitada a 2 m/s y sus 36 rayos
solo ven 4 m: así el X650 solo frena a tiempo hasta ~5 m/s, y a 10,7 m/s necesita ~12 m. Para ir rápido hay que
reentrenar la parte que lee los rayos.

**Pendiente:** fase 2 (darle esa vista en nuestro simulador y registrarla como piloto `navrl` en `dron/pilots.py`);
fase 3 (comparar con el clásico, 60 semillas). Un piloto neuronal cambia la regla "redes solo en percepción": lo
decide el usuario.

## 2026-12-20 (noche, 2) · Búsqueda en Hugging Face de pilotos con IA

**Hecho:** búsqueda en Hugging Face, arXiv y GitHub de pilotos de drones con IA (sección 5 de `docs/INVESTIGACION.md`).
"tAInyPilot" sigue sin aparecer.

**Medido** (X650 ajustado): crucero 69 % del vuelo a 4,2 m/s de media; aterrizaje, despegue y aproximación, el 30 %.

**Decidido:** un piloto neuronal (RAPTOR, G&CNet de MonoRace) cambia el lazo interno, que no es lo que nos frena; no
nos haría más rápidos en la misión. GustPilot (red + INDI) confirma el INDI del hito 24.

**Pendiente, por orden:** aterrizar en diagonal y despegar avanzando (30 % del vuelo); trayectorias de tiempo mínimo
(MINCO, fase 2); trayectoria de respaldo (SUPER/FASTER); reentrenar clásico e híbrido con el X650 ajustado.

## 2026-12-20 (noche) · El X650 vuela un 16-23 % más rápido: no estaba ajustado

**Hecho:**
- El usuario vio en el simulador que el X650 iba lento (~3 m/s de un dron de 12). Causa: nunca se le había ajustado
  (`dron/tuning.py` solo tenía el Mini, el PX4 y el Matrice) y la aceleración y el tirón de misión de fábrica no le
  dejaban pasar de 4 m/s en tramos cortos.
- `tuning.py`: parámetros nuevos `m_acc` y `m_jerk` (aceleración y tirón de misión, hasta los máximos de PX4; los usan
  el planificador, el límite de los sensores y Collision Prevention) y la entrada del X650. `eval/tune.py` los ajusta.
- Corregido: `DRON_TUNED=0` no hacía nada con el piloto clásico. Nuevo: `DRON_TUNING='{"x650": {...}}'` para comparar
  variantes con `eval/bench.py`.

**Medido** (60 semillas por caso, fábrica → ajustado; tabla en `docs/HITOS.md`, hito 25): −16 a −23 % de tiempo en
interfaz, viento, bosque, ciudad, defectos, almacén y almacén estrecho; mismos choques (1 → 1, en el estrecho); la
carrera no cambia (tiene sus valores entrenados).

**Decidido:** se adopta, con los márgenes del planificador de fábrica: los del ajuste (más finos) añadían 2 choques a
1-4 m/s en pasillos. Volver además a la frenada de fábrica de Collision Prevention era peor (más atascos y choques).

**Pendiente:** aterrizar (15 % del vuelo, bajada a 1,5 m/s de PX4) y despegar (6 %) son ahora lo más lento;
reentrenar clásico e híbrido con el X650 ajustado; lo de antes (vuelta a casa con batería baja, atascos en el bosque,
choques del Matrice en el almacén, fase 2).

**Dónde:** `dron/tuning.py`, `dron/mission.py`, `dron/control.py`, `eval/tune.py`, `eval/ajuste_x650.json`, hito 25.

## 2026-12-20 (tarde) · Experimento INDI: el de aceleración se adopta, el de velocidad angular no

**Hecho:**
- `dron/indi.py`: INDI en aceleración (por encima de PX4, puede ir al dron real) e INDI en velocidad angular (en
  lugar del PID de PX4); defectos del dron real (`defects=True`); carga que se suelta en vuelo (`drop_at=t`) con el
  estimador de masa de PX4. Prueba de maniobras `eval/indi.py`; `eval/bench.py` da ahora la distancia a la plataforma.
  8 tests nuevos (`tests/test_indi.py`), 65 en total.
- Fallos encontrados y corregidos por el camino: el INDI de velocidad angular se "cargaba" posado y no despegaba; el
  estimador de masa, con el INDI corrigiendo, no aprendía nunca la masa nueva; la prueba de maniobras usaba la
  velocidad respecto al suelo para la turbulencia (la hacía demasiado lenta y fácil).

**Medido** (X650 con defectos; tablas completas en `docs/HITOS.md`, hito 24):
- Estacionario con viento de 8 m/s y ráfagas: error 0,31 → **0,04 m**. Círculo con viento: 0,31 → 0,14 m.
- Soltar 2 kg: sube 0,52 → **0,19 m** y se recoloca en 0,3 s en vez de 2,2 s.
- Misión de aterrizaje con viento 8 + ráfagas: plataforma a 0,20 → **0,08 m**, 21,4 → 19,9 s. Por encima del límite
  de viento, igual de mejor, pero con rachas de 17,6 m/s choca igual (2/30): **el límite de viento no se sube**.
- Sin cambios en calma, carrera, bosque denso (60 semillas) ni almacén (60 semillas).
- INDI en velocidad angular: solo mejora el rumbo con una hélice dañada (1,2° → 0,04°); la posición, igual.

**Decidido:**
- **INDI en aceleración por defecto** (`DRON_INDI=no` lo quita): cumple lo acordado (mejora con ráfagas y carga, sin más
  choques ni empeorar en calma). Encaja con PX4 tal cual (modo offboard desde el ordenador de a bordo).
- **INDI en velocidad angular, no**: casi no aporta y exigiría modificar el firmware de PX4. Juntos ("ambos") no suman.
- Los defectos del dron real quedan como opción (no por defecto), para no mover todas las tablas anteriores.

- Evaluación principal (3 vuelos por casilla) parecía peor en el almacén y +4 % de tiempo; **confirmado con 60
  semillas por caso** en Mini, PX4 y Matrice (almacén estrecho y normal, calma, carrera, viento): ninguna diferencia
  significativa en contra; a favor, PX4 con viento −2,8 % (p < 0,01) y en calma −1 %. Se queda por defecto en todos.
- Hallazgo: el Matrice choca en el almacén 5-7 de 60 veces, con y sin INDI (con 3 vuelos parecía 100 %).

**Pendiente:**
- Investigar los choques del Matrice en el almacén (5-7/60).
- En el dron real: medir la vibración del acelerómetro (registros ULog) antes de fiarse del INDI.
- Reentrenar las ganancias (autotune y CMA-ES) con el INDI: en la fase 8 del plan de rescate.
- Siguiente: la fase 2 del plan de rescate (edificios de varias plantas).
- El X650 en el almacén más estrecho llega en un 58-80 % de los vuelos (ya pasaba): lo resolverá el dron de interiores.

**Dónde:** `dron/indi.py`, `dron/dynamics.py` (`configure`, INDI de velocidad angular, defectos), `dron/control.py`
(`indi_d`), `dron/sim.py` (`indi`, `defects`, `drop_at`), `eval/indi.py`, `eval/bench.py`, `tests/test_indi.py`;
`docs/HITOS.md` hito 24, `docs/CONTEXTO.md` lección 3l.

## 2026-12-20 · Retomamos tras la pausa; investigación de cómo lo hacen los profesionales

**Estado al volver** (sin cambios en el código desde el 30-09-2026, `main` limpio, commit `33b5911`):
- Hechas las fases 1-6 del simulador y la fase 1 (realismo físico) del plan de rescate. 57 tests.
- Siguiente en el plan de rescate: **fase 2, edificios de varias plantas** (`docs/PLAN_DESARROLLO.md`).

**Hecho:**
- Investigación de lo que hacen los grupos punteros (UZH, TU Delft, MIT, HKU, NTNU) → `docs/INVESTIGACION.md`.
  Lo pidió el usuario tras ver un vídeo sobre pasar de NMPC a un lazo interno INDI y otro sobre "tAInyPilot".
- Esta bitácora, enlazada desde `CLAUDE.md`.

**Aprendido:**
- **NMPC frente a planitud diferencial** (Sun et al., UZH, T-RO 2022): con trayectorias que el dron puede volar, la
  planitud diferencial (lo nuestro desde el hito 18) + **INDI** sigue igual que NMPC + INDI con mucho menos cálculo;
  el INDI reduce el error > 78 %. NMPC solo gana si se le pide más de lo que el dron da.
- **INDI** mide la aceleración angular (giróscopo derivado y filtrado) y corrige el par que falta, en vez de fiarse
  del modelo: compensa ráfagas, carga útil y arrastre sin conocerlos. PX4 no lo trae (su lazo es PID); Paparazzi sí.
- **MonoRace** (TU Delft) ganó la A2RL 2025 con una cámara y una red pequeña de guiado y control a 500 Hz en la
  controladora. Las carreras las ganan redes; el rescate sigue siendo clásico (explicable).
- **"tAInyPilot" no aparece** en la web, arXiv ni GitHub. Lo más parecido: pilotos con redes diminutas (Micro Neural
  Policies 2026, G&CNet de MonoRace) y TinyMPC. Falta el enlace del vídeo para analizarlo.

**Decidido (propuesta, pendiente de que el usuario elija):**
- No hacer NMPC. Candidato nº 1: **INDI** en `dynamics.Multirotor6DOF` (lazo de velocidad angular, y quizá en cascada en
  aceleración) frente al PID de PX4, en el banco con ráfagas y con carga útil que cambia en vuelo. Después, seguir
  con la fase 2 del plan de rescate (edificios), usando las ideas de GBPlanner (exploración local + global y regreso
  por batería) y una cámara térmica en la detección (fase 5).

**Pendiente:** elegir entre INDI primero o la fase 2; el enlace de "tAInyPilot".

**Dónde:** `docs/INVESTIGACION.md`, `docs/BITACORA.md`, `CLAUDE.md`.

---

## 2026-09-30 · Fase 1 del plan de rescate (realismo físico)

**Hecho:** caída de tensión de la batería (autonomía del X650 ~25 min con 10000 mAh) y efecto suelo
(Cheeseman-Bennett). Plan de búsqueda y rescate para el Fenómeno del Niño (Perú) con dos drones: X650 en
exteriores y uno nuevo de interiores. Etiqueta `v1-carrera-x650` con todo lo de carreras.
**Decidido:** redes neuronales solo para ver (detectar personas); vuelo, planificación y control clásicos; sin
embestida en rescate. **Medido:** carreras y evaluación sin cambios; 57 tests.
**Pendiente:** pérdida de empuje con la velocidad y arrastre de rotores (baja prioridad: el rescate va despacio).
**Dónde:** commit `33b5911`; `docs/PLAN_DESARROLLO.md`; `docs/HITOS.md` hito 23.

## 2026-09-26/27 · Física de 4 motores, autotune y entrenamiento; un solo dron (X650)

**Hecho:** `Multirotor6DOF` (sólido rígido con 4 motores y el autopiloto interno de PX4 a 1 kHz); autotune de
ganancias con algoritmo genético por maniobras; prealimentaciones de planitud diferencial (arrastre y giro); tirón a
MPC_JERK_MAX; persecución con consignas alcanzables; embestida en carrera; CMA-ES en el entrenamiento;
comprobación de viento antes de despegar. **Decidido:** se entrena un solo dron, el Holybro X650; enjambre aparcado.
**Medido:** autotune −60 a −64 % de coste en maniobras; círculo 0,40 → 0,14 m de error; híbrido 15,6 → 14,9 s sin
choques. El límite de velocidad no eran los sensores (LiDAR de 40 m: solo −2 a −4 %).
**Dónde:** commit `a8399ce`; `docs/HITOS.md` hitos 1-22; `docs/PLAN_MEJORAS.md`; `docs/ENTRENAMIENTO.md`.

## 2026-09-25 · Fases 3-6, mapas densos y búsqueda más rápida

**Hecho:** búsqueda (barrido, fronteras, bayesiana) con confirmación; objetivo que huye; enjambre (Voronoi);
banco de pruebas con intervalo de Wilson y repeticiones; bosque de densidad máxima y almacén sin GPS (VIO);
trayectorias cosidas; ajuste por dron; detector a 10 Hz con filtro M de N; sprint de carrera.
**Medido:** 58/60 combinaciones al 100 % en los dos modos de mapa; búsqueda 54/54, tiempos −18 a −33 %.
**Dónde:** commits `0c9184e`, `b63703b`, `2a1afdf`; `docs/CONTEXTO.md` lecciones 3c-3h.

## 2026-09-24 · Simulador base y fase 2 (mapa desconocido)

**Hecho:** física con datos reales, viento Dryden, sensores con ruido, Kalman, control en cascada de PX4, A* +
TOPP, terreno, carrera, objetivo en movimiento; el dron construye su mapa (log-odds + ESDF) y replanifica; Collision
Prevention en 72 sectores. **Dónde:** commits `26d6e87` a `6c0f15a`; `docs/CONTEXTO.md` lecciones 3-3b.
