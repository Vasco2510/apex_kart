# PC4: estado y cómo continuar en otra PC

Rutas relativas a `~/piedad/`. Bundle: `backup_pc4/pc4_progress.tar` (md5 en `pc4_progress.tar.md5`), que se extrae con `cd ~/piedad && tar -xf pc4_progress.tar`.

## Qué hay
- `ProyectoDeepLearning/runs/ppo2_c/`: PPO ronda 2.
  - Arrancó desde `ppo_c_u05000`, ganador de t_final_ppo.
  - Opciones: `--kl 0.05 --hours 10 --seed 12 --envs 12`.
  - Contiene `model_uNNNNN.pt` cada 200 actualizaciones, `model.pt` (el último) y `model.log.jsonl`.
- `runs/ppo_c/` (PPO C completo, 6080 actualizaciones) y las carpetas de agente:
  - `ppo_c_u02600`, `ppo_c_u05000`, `ppo_a_u04600`, `ppo_b_u3000`;
  - `loo_a`…`loo_e`, `full_e`, `ft5a_color`, `ft5a_c2`, `ft5a_p2`.
- `runs_lab/`:
  - torneos (`t_loo`, `t_loo2`, `t_known1`, `t_known2`, `t_ppo_c`, `t_final_ppo`, …, con su `results.json`);
  - `WINNER.txt`, `WINNER_report.txt`, logs;
  - scripts: `known.py` (contra 5a), `matrix.py` (pareadas), `pick_winner.py`, `pick_r2c.py`, `after_r2c.sh`.
- `ProyectoDeepLearning/racer/`: código; `ppo.py` es el original (md5 ee561db3). El parche reanudable NO está aplicado: está en `runs_lab/ppo_resume.diff` (se aplica con `patch -p1 < runs_lab/ppo_resume.diff` desde ProyectoDeepLearning; da md5 2815db34).

## Parche de ppo.py (reanudable, SIN APLICAR: runs_lab/ppo_resume.diff)
- `--anchor CKPT`: ancla del KL (por defecto `--init`).
- Cada `--save-every` guarda `<out>.resume.pt` con red, red de valor, sigma, optimizador y contador.
- `--resume <out>.resume.pt` continúa exactamente desde ahí. Probado en PC4: 3 actualizaciones, reanudar, actualizaciones 4–5.
- Reanudación exacta (corridas lanzadas con el parche):
  ```
  python racer/ppo.py --init <init original> --anchor <ancla original> --resume runs/X/model.resume.pt \
    --out runs/X/model.pt --envs 12 --hours <horas que faltan> --seed <otra semilla> --kl 0.05
  ```
  `--hours` cuenta desde que se reanuda. `--seed` conviene cambiarlo para no repetir carreras. El log se sigue escribiendo en el mismo `model.log.jsonl`.

## ppo2_c NO tiene `.resume.pt`
Se lanzó antes del parche, así que solo se puede continuar de forma aproximada desde su último snapshot:
```
python racer/ppo.py --init runs/ppo2_c/model_uNNNNN.pt --anchor runs/ppo_c_u05000/model.pt \
  --sigma 0.15 --out runs/ppo2_c_cont/model.pt --envs 12 --hours <h> --seed 13 --kl 0.05
```
- Se conserva la política y el ancla original.
- La red de valor arranca de cero: unos 100–200 primeros updates de calentamiento.
- Sigma se pone a mano (~0.15 a las 18:15).
- Los updates del log vuelven a empezar desde 1.

## Entorno (todo en la cuenta compartida, sin tocar ~/.bashrc)
```
source ~/piedad/miniforge3/bin/activate stk_new; export XDG_CACHE_HOME=~/piedad/cache
cd ~/piedad/ProyectoDeepLearning
```
- Motor nuevo 0.7.4+lookback.1; toolkit en `~/piedad/toolkit_nuevo/MarioKar`.
- `pip freeze` en `runs_lab/pip_freeze_stk_new.txt`.
- tmux: `~/piedad/miniforge3/envs/stk_new/bin/tmux` (no está en el PATH).

## Plan pendiente de esta noche (si PC4 se apaga, hay que hacerlo a mano)
Lo hace `runs_lab/after_r2c.sh` en PC4 (tmux `piedad_r2c`):
1. Esperar a que termine ppo2_c (~23:10).
2. Puntuar snapshots con `python runs_lab/pick_r2c.py runs/ppo2_c/model.log.jsonl runs/ppo2_c`. A = el mejor; B = el siguiente mejor a 400 o más de A.
3. Armar `runs/ppo2_c_uNNNNN`: agent.py y policy.py de `ppo_c_u05000`, el snapshot como model.pt, agent.json con el name.
4. Torneo `t_r2c`: A, B, `ppo_c_u05000` y `student5a`, con `--seeds 3 --rng-seed 4040 --workers 3 --max-seconds 450 --kart random`.
5. Copiar a PC1 `~/piedad/hub/r2c/` y verificar md5.

## Reglas
- Cuenta compartida: nada de `pkill` global y no tocar `/data`.
- Procesos largos dentro de tmux.

## Cierre de PC4 (28-nov 19:04)
- ppo2_c detenido a mano en la actualización 3509, para apagar PC4.
- `runs/ppo2_c/model.pt` = actualización 3500. Último snapshot guardado: `model_u03400.pt`.
- t_r2c NO se corrió. Pasos para hacerlo en otra PC: REPLICAR.md, sección 6.
