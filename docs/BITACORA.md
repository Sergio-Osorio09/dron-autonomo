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
