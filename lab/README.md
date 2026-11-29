# lab/: pipeline de entrenamiento en las PCs del laboratorio

Guía para cada PC (y su Claude Code) que trabaje en este repo. Léela entera antes de commitear.

> **¿Eres nuevo en el proyecto?** Empieza por [`CONTINUAR.md`](CONTINUAR.md).

## Qué hay aquí
| Ruta | Contenido |
|---|---|
| `lab/racer/` | Pipeline: `teacher.py`, `collect.py` (DAgger), `train.py` (imitación), `ppo.py` (PPO en el simulador), `tournament.py` (torneos), `bench_teacher.py` (lista de 20 pistas) |
| `lab/submission/` | Agente entregable: `agent.py`, `policy.py`, `agent.json`, `requirements.lock.txt`. Los pesos van aparte (ver Modelos) |
| `lab/scripts/` | Utilidades: `known.py`, `matrix.py`, `pick_winner.py`, `pick_r2c.py`, `setup_new_pc.sh`, `make_backup.sh`, `ppo_resume.diff`, `pip_freeze_stk_new.txt` |
| `lab/pcs/pcN/` | Lo de cada PC: `results/<torneo>/results.json`, `train_logs/`, `agents/<nombre>/agent.json`, `MODELS.md`, `ESTADO.md` |

## Regla de oro: qué va a git y qué no
- **Sí:** código, scripts, `results.json` de torneos, logs `.jsonl` de entrenamiento, reportes `.txt`/`.md`, los `agent.json`.
- **No:** `*.pt`, datos (`data/`, rondas de DAgger, ~33 GB), PNG de depuración, entornos. El `.gitignore` de la raíz ya excluye `*.pt`, `data/` y `runs/`.
- **Modelos:** van a Google Drive, a la carpeta `apex_kart_<pcN>/`. En `lab/pcs/pcN/MODELS.md` se anota la md5 de cada `model.pt` y en qué archivo de Drive está. Así cualquiera verifica que tiene el modelo correcto.
- Nunca commitear credenciales (tokens, `rclone.conf`, claves `id_*`), IPs del laboratorio ni correos personales. El repo es **público**.

## Cómo commitear sin pisarse (varias PCs a la vez)
1. Cada PC escribe solo en `lab/pcs/<su_pc>/`, así no hay conflictos.
2. Los cambios a código compartido (`lab/racer/`, `lab/submission/`, `lab/scripts/`) van en commits pequeños y separados. El mensaje empieza con la PC: `pc4: ppo.py --anchor`.
3. Siempre así:
   ```
   git pull --rebase origin main
   git add lab/pcs/pc4 ...
   git commit -m "pc4: t_r2c resultados"
   git push origin main
   ```
   Si el push es rechazado, repetir `git pull --rebase` y `git push`. Nunca `push --force` en `main`.
4. Antes de cambiar un script compartido, hacer `git pull` y avisar a la Mac (coordinadora).
5. Identidad de git solo en el repo, nunca global (la cuenta Ubuntu es compartida):
   `git config user.name "pcN-lab"` y `git config user.email "pcN-lab@users.noreply.github.com"`.
6. Autenticación: una deploy key por PC, dentro de `~/piedad/.ssh/`, registrada en GitHub → Settings → Deploy keys → "Allow write access". Se usa solo en este repo:
   `git config core.sshCommand "ssh -i ~/piedad/.ssh/id_apex -o IdentitiesOnly=yes"`.

## Datos en Google Drive
Ver [`DRIVE.md`](DRIVE.md): estructura, cómo se sube, cómo compartir y descargar, md5.

## Montar una PC nueva desde cero
1. `mkdir -p ~/piedad && cd ~/piedad && git clone git@github.com:Vasco2510/apex_kart.git`
2. Bajar de Drive el paquete de la PC de la que se continúa (p. ej. `apex_kart_pc4/pc4_progress.tar`). Verificar la md5 con `pc4_progress.tar.md5` y hacer `cd ~/piedad && tar -xf pc4_progress.tar`. Contiene `ProyectoDeepLearning/` (código y modelos), `toolkit_nuevo/` (motor con su wheel), `runs_lab/` y las guías.
3. `bash ~/piedad/backup_pc4/setup_new_pc.sh` instala Miniforge en `~/piedad`, el entorno `stk_new` con torch 2.15 cu132, el motor PySuperTuxKart2 0.7.4+lookback.1 y el toolkit. Verifica con `stk_agent doctor`. No toca `~/.bashrc`.
4. Cada sesión:
   ```
   source ~/piedad/miniforge3/bin/activate stk_new
   export XDG_CACHE_HOME=~/piedad/cache
   cd ~/piedad/ProyectoDeepLearning
   ```
   Los procesos largos siempre van dentro de `tmux` (está dentro del entorno).
5. El paso a paso detallado está en `backup_pc4/REPLICAR.md`, dentro del paquete.

## Estado del proyecto (28-nov, desde PC4)
- **Base:** `student5a` (imitación + DAgger).
- **PPO desde 5a:** las 4 corridas, A, B y C (lab) más D (Mac), mejoran a 5a.
- **`t_final_ppo`** (60 carreras, rng-seed 789; diferencia de posición contra 5a, negativa = mejor):
  - `ppo_c_u05000`: −1.70 [−2.58, −0.80]. Es el GANADOR.
  - `ppo_b_u3000`: −1.17.
  - `ppo_a_u04600`: −0.98.
  - Entre los PPO la diferencia no es significativa.
- **PPO ronda 2 (`ppo2_c`)** desde `ppo_c_u05000`, con `--kl 0.05`. Detenido al apagar PC4 en la actualización 3509 de ~6000 (`model.pt` = u3500). Su posición en entrenamiento no mejoraba y la KL frente al ancla subía hasta ~0.17. Snapshots en el paquete de Drive.
- **Pendiente:** torneo `t_r2c` (2 snapshots de ppo2_c contra `ppo_c_u05000` y 5a, `--seeds 3 --rng-seed 4040`). Pasos en `backup_pc4/REPLICAR.md`, sección 6.
- **Hallazgos que siguen abiertos:**
  - Pistas débiles: stk_enterprise, volcano_island, minigolf. Falla la percepción del camino.
  - La pista `mines` hace caer el motor: descartada.
  - Los modelos LOO no generalizan a pistas no vistas.

## Reglas de las PCs del laboratorio (cuenta Ubuntu compartida con otros grupos)
- Todo lo nuestro va en `~/piedad/`. Nada de `conda init` ni tocar `~/.bashrc`, `~/.ssh` ni `~/.gitconfig` globales.
- NUNCA `pkill -f python` ni otros `pkill` globales: matar solo PIDs o grupos de procesos propios.
- No tocar `/data` ni carpetas de otros grupos.
- Carga del sistema por debajo de ~20; vigilar el disco (cortar si quedan menos de 3 GB).
- Hacer `/logout` de Claude Code al terminar.
