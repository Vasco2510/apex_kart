#!/bin/bash
set -u
L=~/piedad/runs_lab; P=~/piedad/ProyectoDeepLearning; SP=644646
source ~/piedad/miniforge3/bin/activate stk_new; export XDG_CACHE_HOME=~/piedad/cache; cd $P
S="ssh -i $HOME/piedad/.ssh/id_piedad -o BatchMode=yes -o ConnectTimeout=20"; R=${HUB:?export HUB=usuario@ip_de_la_PC_hub}
echo "$(date) waiting for ppo2_c pid $SP"
while kill -0 $SP 2>/dev/null; do sleep 60; done
echo "$(date) ppo2_c ended"; tail -2 $L/ppo2_c.out | cut -c1-200
python $L/pick_r2c.py runs/ppo2_c/model.log.jsonl runs/ppo2_c > $L/r2c_scores.txt || { echo "pick failed"; exit 1; }
cat $L/r2c_scores.txt
A=$(grep -o "A=u[0-9]*" $L/r2c_scores.txt | cut -d= -f2); B=$(grep -o "B=u[0-9]*" $L/r2c_scores.txt | cut -d= -f2)
for u in $A $B; do
  d=runs/ppo2_c_$u; [ -e $d ] && { echo "$d exists, abort"; exit 1; }
  mkdir $d && cp runs/ppo_c_u05000/agent.py runs/ppo_c_u05000/policy.py $d/ && cp runs/ppo2_c/model_$u.pt $d/model.pt
  python -c "import json;j=json.load(open('runs/ppo_c_u05000/agent.json'));j['name']='ppo2_c_$u';json.dump(j,open('$d/agent.json','w'),indent=2)"
  md5sum $d/*
  python -c "
import sys; sys.path.insert(0,'$d'); import importlib.util,json,numpy as np
s=importlib.util.spec_from_file_location('ag','$d/agent.py'); m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
print('smoke import ok', '$d')" || { echo "smoke failed $d"; exit 1; }
done
[ -e $L/t_r2c ] && { echo "t_r2c exists, abort"; exit 1; }
setsid python racer/tournament.py runs/ppo2_c_$A/agent.json runs/ppo2_c_$B/agent.json runs/ppo_c_u05000/agent.json runs/student5a/agent.json \
  --seeds 3 --rng-seed 4040 --workers 3 --max-seconds 450 --kart random --out $L/t_r2c > $L/t_r2c.txt 2>&1 &
TP=$!
while kill -0 $TP 2>/dev/null; do
  a=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
  [ "$a" -lt 3 ] && { echo "$(date) LOWDISK ${a}G -> stopping t_r2c"; kill -TERM -- -$TP; break; }
  echo "$(date +%H:%M) load $(cut -d' ' -f1 /proc/loadavg)" >> $L/t_r2c.load; sleep 60
done
wait $TP; echo "$(date) t_r2c EXIT=$?"
{ python $L/known.py $L/t_r2c/results.json ppo2_c_$A,ppo2_c_$B,ppo_c_u05000 | sed 's/np.float64(\([^)]*\))/\1/g'
  python $L/matrix.py $L/t_r2c/results.json ppo2_c_$A,ppo2_c_$B,ppo_c_u05000,student5a; } > $L/t_r2c_report.txt 2>&1
cat $L/t_r2c_report.txt
# copy to PC1 (same route only; retry up to 2h)
for i in $(seq 1 12); do
  if $S $R 'mkdir -p ~/piedad/hub/r2c ~/piedad/runs_lab/t_loo ~/piedad/runs_lab/t_loo2'; then
    rsync -a -e "$S" runs/ppo2_c_$A runs/ppo2_c_$B $L/t_r2c/results.json $L/r2c_scores.txt $L/t_r2c_report.txt $R:piedad/hub/r2c/ &&
    rsync -a -e "$S" $L/t_loo/results.json $R:piedad/runs_lab/t_loo/ && rsync -a -e "$S" $L/t_loo2/results.json $R:piedad/runs_lab/t_loo2/ &&
    { (cd runs && md5sum ppo2_c_$A/* ppo2_c_$B/*; cd $L && md5sum t_r2c/results.json r2c_scores.txt t_r2c_report.txt) | sed 's|t_r2c/results.json|results.json|' | sort > $L/r2c_local.md5
      $S $R 'cd ~/piedad/hub/r2c && md5sum ppo2_c_*/* results.json r2c_scores.txt t_r2c_report.txt' | sort > $L/r2c_remote.md5
      diff $L/r2c_local.md5 $L/r2c_remote.md5 && echo "R2C MD5 OK"
      $S $R 'md5sum ~/piedad/runs_lab/t_loo/results.json ~/piedad/runs_lab/t_loo2/results.json'; md5sum $L/t_loo/results.json $L/t_loo2/results.json
      echo "COPY DONE $(date)"; break; }
  fi
  echo "$(date) PC1 copy attempt $i failed"; sleep 600
done
echo "ALL DONE $(date)"
