#!/bin/bash
# Prepara una PC Linux x86-64 nueva (glibc >= 2.34, GPU NVIDIA con driver para CUDA 13.2) para seguir el entrenamiento.
# Uso:  mkdir -p ~/piedad && cd ~/piedad && tar -xf /ruta/pc4_progress.tar && bash backup_pc4/setup_new_pc.sh
# Todo queda dentro de ~/piedad. No ejecuta conda init ni toca ~/.bashrc.
set -eu
cd ~/piedad
F=runs_lab/pip_freeze_stk_new.txt
[ -f $F ] && [ -d toolkit_nuevo/MarioKar ] && [ -d ProyectoDeepLearning/racer ] || { echo "Extrae primero pc4_progress.tar en ~/piedad"; exit 1; }
ldd --version | head -1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || echo "AVISO: no hay nvidia-smi (sin GPU, PPO ira en CPU y muy lento)"

# 1) Miniforge propio en ~/piedad/miniforge3
if [ ! -x ~/piedad/miniforge3/bin/conda ]; then
  curl -fL -o Miniforge3.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash Miniforge3.sh -b -p ~/piedad/miniforge3 && rm Miniforge3.sh
fi
source ~/piedad/miniforge3/bin/activate

# 2) Entorno stk_new: Python 3.11 + tmux
conda env list | grep -q "/stk_new$" || conda create -y -n stk_new python=3.11 tmux
conda activate stk_new
python -m pip install --upgrade pip

# 3) torch 2.15.0 con CUDA 13.2 (el índice cu132 trae los nvidia-* y triton)
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132

# 4) Resto de paquetes con las versiones exactas de PC4 (sin torch/nvidia/cuda/triton, sin rutas locales)
grep -vE '^(#|-e |torch==|triton==|nvidia-|cuda-)|@ file:' $F > /tmp/req_stk_new_$$.txt
pip install -r /tmp/req_stk_new_$$.txt; rm -f /tmp/req_stk_new_$$.txt

# 5) Motor nuevo (wheel incluida) + toolkit editable (stk-agent 0.6.8)
pip install toolkit_nuevo/MarioKar/native/wheels/pysupertuxkart2-0.7.4+lookback.1-cp311-cp311-manylinux_2_34_x86_64.whl
pip install -e toolkit_nuevo/MarioKar

# 6) Comprobaciones
export XDG_CACHE_HOME=~/piedad/cache   # la primera vez el motor descarga ~800 MB de assets aqui
python -c "import torch, PIL, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'pillow', PIL.__version__)"
( cd toolkit_nuevo/MarioKar && python -m stk_agent doctor --engine --look-back --config configs/test_collect.json )
md5sum ProyectoDeepLearning/racer/ppo.py ProyectoDeepLearning/runs/ppo_c_u05000/model.pt
echo "SETUP OK. Sigue con backup_pc4/REPLICAR.md (paso 4)."
