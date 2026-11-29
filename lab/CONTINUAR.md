# Cómo continuar el trabajo (guía para un compañero nuevo)

Si llegas al proyecto sin haber estado en las sesiones anteriores, empieza aquí.

## 0. Qué necesitas pedir al dueño del repo
1. **Acceso de escritura al repo:** que te añada como colaborador, o una deploy key de tu PC (ver `lab/README.md`, sección "Cómo commitear").
2. **Lectura de la carpeta de Drive** `apex_kart_pc4/`, con tu correo @utec.edu.pe. El enlace va en `lab/DRIVE.md`.
3. Saber **qué PC te toca** (pc1, pc2, …). Es el nombre de tu carpeta `lab/pcs/pcN/` y del commit (`pcN: …`).

## 1. Leer, en este orden (unos 15 min)
1. `lab/README.md`: reglas del repo y de las PCs compartidas, y el estado del proyecto.
2. `lab/DRIVE.md`: dónde están los modelos y cómo bajarlos.
3. `lab/pcs/pc4/REPLICAR.md`: montar una PC desde cero, paso a paso.
4. `lab/pcs/pc4/RESUME.md`: en qué quedó PC4 y cómo seguir su entrenamiento.
5. `lab/pcs/pc4/results/WINNER_report.txt`: el último torneo serio (t_final_ppo).

## 2. Montar tu PC (Linux, unos 30–60 min)
```
mkdir -p ~/piedad && cd ~/piedad
git clone git@github.com:Vasco2510/apex_kart.git          # o https://... si solo vas a leer
# descarga de Drive pc4_progress.tar y pc4_progress.tar.md5 a ~/piedad/  (ver lab/DRIVE.md)
md5sum pc4_progress.tar          # debe coincidir con el valor de pc4_progress.tar.md5 (y con la tabla de DRIVE.md)
tar -xf pc4_progress.tar
bash ~/piedad/backup_pc4/setup_new_pc.sh                  # Miniforge + entorno stk_new + motor; verifica con stk_agent doctor
```
El `.md5` trae la ruta `backup_pc4/pc4_progress.tar`. Si el tar está en `~/piedad/`, compara el valor a mano o usa `md5sum -c` después de moverlo a `backup_pc4/`.

En cada sesión:
```
source ~/piedad/miniforge3/bin/activate stk_new
export XDG_CACHE_HOME=~/piedad/cache
cd ~/piedad/ProyectoDeepLearning
```
Haz la prueba rápida de `REPLICAR.md`, sección 4, antes de lanzar nada largo.

## 3. Qué hacer después (por prioridad)
| # | Tarea | Por qué | Cómo |
|---|---|---|---|
| 1 | **Torneo `t_r2c`** | ppo2_c (ronda 2 desde el ganador) se detuvo sin evaluarse | `REPLICAR.md`, sección 6. Elegir snapshots con `lab/scripts/pick_r2c.py` y torneo con `--seeds 3 --rng-seed 4040` |
| 2 | Revisar la KL en `racer/ppo.py` | En PPO C y en ppo2_c la KL frente al ancla sube sin freno (~0.17 con `--kl 0.05`) y la posición en entrenamiento no mejora | Probar un `--kl` mayor o un recorte de KL; comparar en torneo contra `ppo_c_u05000` |
| 3 | Pistas débiles: stk_enterprise, volcano_island, minigolf | La percepción no reconoce el camino; PPO no lo arregla | DAgger dirigido a esas pistas desde `ppo_c_u05000` (`racer/collect.py --tracks …`) |
| 4 | Torneos más grandes | Con 40–60 carreras solo se detecta ~1 puesto de diferencia; 5a varía de 3.85 a 5.68 según el torneo | 5–6 semillas, repartidas entre PCs por `--tracks`, y luego juntar los `results.json` |

Para seguir el PPO interrumpido, `REPLICAR.md` sección 5 trae dos opciones: A (desde el último snapshot de ppo2_c) y B (ronda nueva desde `ppo_c_u05000`). Para que tu corrida se pueda reanudar si se apaga la PC, aplica antes `lab/scripts/ppo_resume.diff`.

## 4. Al terminar tu sesión
1. Respaldo: `bash ~/piedad/backup_pc4/make_backup.sh`. Sube el paquete a `apex_kart_pcN/` en Drive y comprueba las md5 (`lab/DRIVE.md`).
2. Repo: copia resultados y logs a `lab/pcs/pcN/`, anota las md5 de los modelos en `lab/pcs/pcN/MODELS.md` y luego `git pull --rebase` → `commit` → `push`.
3. Escribe en `lab/pcs/pcN/ESTADO.md` qué corre, qué terminó y qué sigue.
4. En una PC compartida, borra tus credenciales: `rm -rf ~/piedad/.rclone`, y la deploy key si no vuelves. Haz `/logout` en Claude Code.

## Si usas Claude Code
Dale como contexto este archivo y `lab/README.md`. Las reglas de la cuenta compartida (no `pkill` global, no tocar `/data` ni `~/.bashrc`, todo en `~/piedad`, procesos largos en tmux) son obligatorias.
