# Datos y modelos en Google Drive

Git solo lleva código, resultados y logs. Los pesos (`*.pt`), los paquetes de cada PC y los datos grandes van a Google Drive, a la cuenta del dueño del proyecto (UTEC, 5 TB).

## Estructura
```
Mi unidad/
  apex_kart_pc4/                   <- una carpeta por PC: apex_kart_pc1/, apex_kart_pc2/, ...
    pc4_progress.tar               paquete completo de la PC (1.3 GB)
    pc4_progress.tar.md5           md5 del paquete
    pc4_progress.contents.txt      lista de archivos del tar (tamaño y ruta), para mirar sin bajarlo
    REPLICAR.md                    pasos para montar una PC nueva y continuar
    RESUME.md                      estado de la PC al cerrarla
    setup_new_pc.sh                instalador del entorno (Miniforge + stk_new + motor)
    make_backup.sh                 script que genera el .tar
```

## Qué contiene `pc4_progress.tar`
Se extrae en `~/piedad/` y deja:
- `ProyectoDeepLearning/racer/`: código.
- `ProyectoDeepLearning/runs/<agente>/`: `agent.json`, `agent.py`, `policy.py` y `model.pt`.
  - Agentes: student5a, student4, ppo_c_u05000 (ganador), ppo_c_u02600, ppo_a_u04600, ppo_b_u3000, loo_a…e, full_e, ft5a_color, ft5a_c2 y ft5a_p2.
  - Las md5 de cada `model.pt` están en `lab/pcs/pc4/MODELS.md`.
- `ProyectoDeepLearning/runs/ppo_c/`: PPO C completo (snapshots cada 200 actualizaciones y log).
- `ProyectoDeepLearning/runs/ppo2_c/`: PPO ronda 2, detenido en la actualización 3509. `model.pt` es la actualización 3500 y hay snapshots `model_u00200` … `model_u03400`.
- `toolkit_nuevo/`: motor PySuperTuxKart2 0.7.4+lookback.1, con la wheel incluida, y toolkit stk-agent 0.6.8.
- `runs_lab/`: torneos con su `results.json`, reportes y scripts.
- `backup_pc4/`: las guías y el instalador.

Las rondas de datos DAgger (~33 GB) NO están en este paquete.

## Cómo se genera y se sube (lo que hace cada PC)
1. `bash ~/piedad/backup_pc4/make_backup.sh` escribe el `.tar` a `.tmp`, lo verifica y lo cambia por el anterior. Solo hay una copia. No lo genera si quedarían menos de 4 GB libres.
2. Subida con rclone, con el token guardado solo en `~/piedad/.rclone/` y permiso mínimo `drive.file`:
   ```
   export RCLONE_CONFIG=~/piedad/.rclone/rclone.conf
   ~/piedad/bin/rclone config create gdrive drive scope=drive.file      # login una vez, en el navegador de la PC
   ~/piedad/bin/rclone copy ~/piedad/backup_pc4/ gdrive:apex_kart_pcN/ --include "pcN_progress.tar*" --include "*.md" --include "*.sh"
   ~/piedad/bin/rclone md5sum gdrive:apex_kart_pcN/                       # comparar con md5sum local
   rm -rf ~/piedad/.rclone                                                # borrar el token al terminar (cuenta compartida)
   ```
   Con la cuenta @utec.edu.pe, el login puede dar `access_denied` la primera vez. Reintentarlo funcionó en PC4.
3. Anotar en `lab/pcs/pcN/MODELS.md` qué modelos hay y su md5, y commitear.

## Cómo leer los datos desde otra PC
El dueño comparte la carpeta `apex_kart_pcN/` desde drive.google.com: clic derecho → Compartir. Hay dos opciones:
- **Recomendado:** añadir los correos del equipo, o "Cualquier persona de utec.edu.pe con el enlace". Así se puede leer y nada es público.
- "Cualquier persona con el enlace": cualquiera que tenga el enlace puede descargar.

Enlace de la carpeta de PC4: `PENDIENTE: el dueño pega aquí el enlace de compartir`

Para descargar:
- **Navegador:** abrir el enlace y descargar `pc4_progress.tar` y `.md5`.
- **Terminal, si la carpeta es "cualquiera con el enlace":** `gdown` ya viene en el entorno `stk_new`.
  ```
  gdown --folder "<enlace de la carpeta>" -O ~/piedad/
  ```
- **Terminal, con una cuenta que tenga acceso:** rclone con la cuenta propia y `scope=drive.readonly`.
  ```
  ~/piedad/bin/rclone config create gdrive drive scope=drive.readonly
  ~/piedad/bin/rclone copy "gdrive:apex_kart_pc4" ~/piedad/ --drive-shared-with-me
  ```

Después, siempre:
```
cd ~/piedad && [ "$(md5sum < pc4_progress.tar | cut -c1-32)" = "$(cut -c1-32 pc4_progress.tar.md5)" ] && echo MD5 OK && tar -xf pc4_progress.tar
bash backup_pc4/setup_new_pc.sh
```
Sigue `backup_pc4/REPLICAR.md` (y `lab/README.md`).

## md5 vigentes (28-nov 19:05)
| Archivo | md5 |
|---|---|
| `pc4_progress.tar` | `cce2696eb2059e08d77b56ea426a3009` |
