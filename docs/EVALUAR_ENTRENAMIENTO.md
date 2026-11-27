# Cómo se entrena y dónde están los datos (traspaso para otro agente)

Estado verificado el 2026-11-27. Lo que no está en este archivo: bitácora en `AVANCE.md`, estado por fase en `PLAN_PROYECTO.md`, convenciones en `ESTRUCTURA.md`.

## 1. Método en una línea

Un **profesor programado** (no aprendido) con información privilegiada conduce en el simulador y etiqueta cada paso. Un **estudiante CNN** que solo ve RGB lo imita (behaviour cloning). Las rondas de **DAgger** hacen conducir al estudiante una parte del tiempo y el profesor corrige.

| Pieza | Archivo | Qué hace |
|---|---|---|
| Profesor | `training/teacher.py` | Pure pursuit sobre la línea central (`path_nodes`), lookahead `7 + 0.55·v` (máx. 30 m), freno por curvatura, nitro conservador, rescate por pulso si está quieto ~3 s. Opciones apagadas por defecto: `--items`, `--fire`, `--drift`. |
| Generación | `training/dagger.py` | Corre carreras de 8 karts (dificultad 2). Cada ~2 s decide quién conduce: profesor (prob. `beta`, con ruido OU en el giro) o estudiante. **La etiqueta es siempre la del profesor.** Guarda 1 de cada 2 pasos (`stride 2`). |
| Orquestador | `tools/overnight.py` | Lanza `dagger.py` en paralelo (3 workers; 4 da OOM en este PC), reintenta, sube a Drive y escribe `_DONE` al final. |
| Entrenamiento | `training/train_bc.py` vía `training/pipeline.py` | Lo ejecuta el notebook `colab/entrenar.ipynb` (generado por `tools/make_notebooks.py`) con un preset de `configs/train/`. |
| Estudiante | `agents/bc_cnn/model.py`, `agent.py` | CNN de 4 conv, entrada 3 cuadros 160x90 apilados (separación 2 a 30 Hz). Salida: giro (regresión `tanh` o 21 clases) + 5 logits (accel, brake, nitro, drift, fire). `rescue` lo pone una **regla anti-atasco** en `agent.py`, no la red. |
| Evaluación | `tools/evaluate.py` vía `tools/apex.py eval` | Carreras reales en el simulador con el protocolo del curso (agente en subproceso, lock-step). |

## 2. Dónde están los datos

Drive, cuenta Gmail, remote rclone `gmail`, raíz `gmail:UTEC/DEEP/`.

| Ruta | Contenido |
|---|---|
| `apex_kart_processed/teacher_r0/` | 120 episodios, solo profesor (sin estudiante, ruido OU 0.3). Prefijo `t0_` |
| `apex_kart_processed/teacher_r1/` | 60 episodios DAgger con estudiante r0 (`beta 0.5`). Prefijo `t1_` |
| `apex_kart_processed/teacher_r2/` | 80 episodios: 40 pistas **al revés** con estudiante r0 (`t2r_`) + 40 adelante con estudiante r1 (`t2_`) |
| `apex_kart_processed/{v1,elite,smoke}/` | Datos humanos antiguos (abandonados: peor que el profesor) |
| `apex_kart_runs/<corrida>/` | Salida de entrenamiento: `model.pt` (mejor), `model_last.pt`, `epNN.pt`, `log.json`, `label_rates.json` |
| `apex_kart_code/` | Copia del repo que usa Colab (`python tools/apex.py sync`) |
| `MarioKart_copia/` | Datos crudos de los grupos del curso (sin uso en la ruta actual) |

Cada carpeta de ronda tiene `_DONE` cuando la generación terminó. El pipeline lo espera antes de entrenar.

### Formato de un episodio (`<ronda>/<id>/`)

- `frames.npy`: `uint8 [N, 90, 160, 3]`, RGB con HUD, reducido x4, un cuadro cada 2 pasos del motor.
- `labels.npz`:
  - `actions [N,7]`: steer, accel, brake, nitro, drift, fire, rescue (del profesor).
  - `phase_id`.
  - `aux_*`: speed, distance_down_track, overall_distance, position, finished_laps, energy, is_on_road, jumping, has_finished_race.
  - Desde el commit `995c185` también `aux_lat`, `aux_hdg`, `aux_ang5/10/20/40`, `aux_curve`. **r0 a r2 NO los tienen**, porque se generaron antes.
- `info.json`: pista, semilla, `reverse`, `student`, `beta`, `noise`, y `result` (terminó, tiempo, posición).

Para inspeccionar sin descargar todo: `rclone cat gmail:UTEC/DEEP/apex_kart_processed/teacher_r0/t0_abyss_s1/info.json`.

## 3. Presets y corridas

| Preset | Datos | Cambios | Estado |
|---|---|---|---|
| `teacher_r0` | r0 | base (Huber sobre `tanh`) | entrenado, evaluado |
| `teacher_r1` | r0+r1 | igual | entrenado, evaluado |
| `teacher_r2` | r0+r1+r2 | igual | **no entrenado** |
| `teacher_r2_bins` | r0+r1+r2 | giro en 21 clases, `pos_weight` brake/nitro, aumento color/ruido, selección por error en curvas, aux speed/is_on_road | **entrenado en Drive, sin descargar ni evaluar** |
| `teacher_r2_binsaux` | r0+r1+r2 | + cabezas geométricas | **no entrenado**; con r0 a r2 equivale casi a `bins` (faltan etiquetas geométricas) |

Validación offline: pistas fuera del entrenamiento `candela_city`, `scotland`, `snowtuxpeak`.

Tasas de etiquetas (r0+r1+r2, `bc_teacher_r2_bins/label_rates.json`): accel 0.947, brake 0.053, nitro 0.019, drift 0, fire 0.

## 4. Resultados hasta ahora (1 semilla, `laps 1`, 8 karts, dificultad 2)

| Modelo | lighthouse | abyss | scotland* | candela_city* | snowtuxpeak* |
|---|---|---|---|---|---|
| r0 | termina | termina | 157 m | 459 m | 692 m |
| r1 | termina 48 s | 72 m | **termina 98 s** | 151 m | 444 m |
| r1 + anti-atasco | — | **termina 84 s** | — | 722 m | 732 m |

\* pistas no vistas. Siempre posición 8/8. Resúmenes en `results/evals/`.

Para comparar, el profesor termina las 21 pistas jugables en posiciones 5 a 8. Ninguna variante de profesor más agresivo lo mejoró (`results/sweep_teacher*.json`).

## 5. Cómo reproducir o evaluar

Python del repo: `C:\Users\Yuri Abel\venvs\apex\Scripts\python.exe` (3.11).

```text
python tools/apex.py status                       # corridas en Drive y última época
python tools/apex.py pull bc_teacher_r2_bins      # -> agents/bc_cnn/weights/bc_teacher_r2_bins/model.pt
python tools/apex.py eval bc_teacher_r2_bins --tracks candela_city scotland snowtuxpeak lighthouse abyss --seeds 1
python tools/evaluate.py <manifest> --tracks scotland --seeds 1 --video --out runs/<nueva>   # video, máx. 2 carreras (RAM)
python tools/progreso.py <N>                      # avance de una ronda de generación
python tools/make_final.py <corrida>              # arma agents/bc_cnn/final/ (entrega, pesos versionados)
```

Comparar siempre con la regla anti-atasco activa (está en `agent.py` por defecto, `unstick: true`).

## 6. Defectos conocidos (revisión del 2026-11-15)

1. **El profesor es el techo, y es lento** (posiciones 5 a 8). Clonarlo no puede ganar carreras.
2. **Los botones casi no se aprenden**, por las tasas de arriba: la red tiende a "acelerar siempre, nunca nitro".
3. **Con Huber sobre `tanh`, el giro se promedia** (giros tímidos). `bins` intenta corregirlo, sin evaluar aún.
4. **La evaluación es ruidosa**: 1 semilla y 5 pistas. La val loss predice mal cómo conduce: r1 tiene peor val loss que r0 porque su validación incluye estados más difíciles, no por ser peor.
5. **Pendiente de probar**: el enfoque modular (la red predice geometría y un controlador explícito actúa). Necesita una ronda nueva generada con el `dagger.py` actual, para tener `aux_lat/hdg/ang*`.

## 7. Restricciones prácticas

- PC: 4 núcleos, 16 GB RAM, a menudo con menos de 1.5 GB libres. Máximo 3 simuladores a la vez.
- El simulador va a ~2x tiempo real por proceso. Una ronda de 40 carreras tarda ~1.5 h.
- Colab: GPU L4, ~15 s por época; un preset tarda 10–40 min según la copia de datos. El saldo se ve en la web de Colab.
- La pista `mines` cuelga el motor (`--skip-tracks mines`), y las pistas no listadas en `assets` también.
