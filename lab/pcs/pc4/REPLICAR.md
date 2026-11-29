# Replicar el trabajo de PC4 en otra PC Linux desde cero

Requisitos de la PC nueva:
- Linux x86-64 con glibc 2.34 o superior (Ubuntu 22.04+).
- GPU NVIDIA con driver para CUDA 13.2 (PC4: RTX PRO 4000 Blackwell, driver 595).
- Unos 12 GB libres.
- Internet para Miniforge, PyPI y la descarga de assets del motor.

El proyecto NO es un repositorio git: todo viaja en `pc4_progress.tar`.

## 1. Llevar el paquete
Copiar `~/piedad/backup_pc4/pc4_progress.tar` y `pc4_progress.tar.md5` desde PC4 (scp o USB) y verificar:
```
mkdir -p ~/piedad && cd ~/piedad
md5sum pc4_progress.tar      # comparar con el valor de pc4_progress.tar.md5
tar -xf pc4_progress.tar
```
Se crean `ProyectoDeepLearning/` (racer, submission, MarioCar, runs/…), `toolkit_nuevo/`, `runs_lab/` y `backup_pc4/`.
Opcional: copiar también `~/piedad/cache/` (1.2 GB, assets del motor) para no descargarlos.

## 2. Instalar el entorno (unos 15–30 min)
```
bash ~/piedad/backup_pc4/setup_new_pc.sh
```
Todo queda en `~/piedad`; no toca `~/.bashrc`. Instala:
- Miniforge en `~/piedad/miniforge3`;
- el entorno `stk_new` con Python 3.11 y tmux;
- torch 2.15.0 con CUDA 13.2 y el resto de paquetes con las versiones exactas de PC4 (pillow 13.0.0 importa);
- el motor PySuperTuxKart2 0.7.4+lookback.1, desde la wheel incluida;
- el toolkit stk-agent 0.6.8.

Al final corre `stk_agent doctor` y debe terminar sin error. Debe decir `cuda True`.

## 3. Cada sesión
```
source ~/piedad/miniforge3/bin/activate stk_new
export XDG_CACHE_HOME=~/piedad/cache
cd ~/piedad/ProyectoDeepLearning
```
Procesos largos dentro de `tmux` (está dentro del entorno).

## 4. Prueba rápida (unos 5 min)
```
python racer/ppo.py --init runs/ppo_c_u05000/model.pt --out ~/piedad/runs_lab/ppo_smoke/model.pt \
  --envs 2 --rollout 64 --minibatch 32 --updates 3 --save-every 1
python racer/tournament.py runs/student5a/agent.json runs/ppo_c_u05000/agent.json --tracks lighthouse \
  --seeds 1 --workers 1 --max-seconds 200 --out ~/piedad/runs_lab/t_smoke
```
Después borrar `ppo_smoke` y `t_smoke`.

## 5. Continuar el entrenamiento
Elegir UNA opción.

**A) Seguir ppo2_c donde quedó (aproximado).** ppo2_c no guarda red de valor ni optimizador. Se sigue desde su último snapshot, manteniendo el ancla original:
```
patch -p1 < ~/piedad/runs_lab/ppo_resume.diff        # añade --anchor y --resume (md5 2815db34)
tmux new -s ppo2c_cont
python racer/ppo.py --init runs/ppo2_c/model_uNNNNN.pt --anchor runs/ppo_c_u05000/model.pt --sigma 0.15 \
  --out runs/ppo2_c_cont/model.pt --envs 12 --hours <horas> --seed 13 --kl 0.05
```
Con el parche, ppo2_c_cont sí guarda `model.resume.pt`. Si esa PC también se apaga, se reanuda exacto con:
`--resume runs/ppo2_c_cont/model.resume.pt` (mismos `--init`, `--anchor` y `--out`).

**B) Ronda nueva desde el ganador** (si ppo2_c ya terminó en PC4):
```
python racer/ppo.py --init runs/ppo_c_u05000/model.pt --out runs/ppo3/model.pt --envs 12 --hours 10 --seed 20 --kl 0.05
```

## 6. Evaluar snapshots (lo que hace `runs_lab/after_r2c.sh` en PC4)
```
python ~/piedad/runs_lab/pick_r2c.py runs/ppo2_c/model.log.jsonl runs/ppo2_c     # elige A y B
mkdir runs/ppo2_c_uNNNNN
cp runs/ppo_c_u05000/{agent.py,policy.py} runs/ppo2_c_uNNNNN/
cp runs/ppo2_c/model_uNNNNN.pt runs/ppo2_c_uNNNNN/model.pt
# agent.json: copiar el de ppo_c_u05000 y cambiar "name"
python racer/tournament.py runs/ppo2_c_uA/agent.json runs/ppo2_c_uB/agent.json runs/ppo_c_u05000/agent.json \
  runs/student5a/agent.json --seeds 3 --rng-seed 4040 --workers 3 --max-seconds 450 --kart random --out ~/piedad/runs_lab/t_r2c
python ~/piedad/runs_lab/known.py ~/piedad/runs_lab/t_r2c/results.json ppo2_c_uA,ppo2_c_uB,ppo_c_u05000
python ~/piedad/runs_lab/matrix.py ~/piedad/runs_lab/t_r2c/results.json ppo2_c_uA,ppo2_c_uB,ppo_c_u05000,student5a
```

## Reglas (cuenta compartida en el laboratorio)
- Nada de `conda init` ni tocar `~/.bashrc`.
- Nada de `pkill -f python`: matar solo PIDs o grupos propios.
- No tocar `/data`.
- Mantener la carga por debajo de ~20.
