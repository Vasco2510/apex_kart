#!/bin/bash
# Autonomous: wait tournaments -> report -> WINNER on PC1 hub -> launch PPO round 2 + disk watcher
set -u
L=~/piedad/runs_lab; P=~/piedad/ProyectoDeepLearning
source ~/piedad/miniforge3/bin/activate stk_new; export XDG_CACHE_HOME=~/piedad/cache; cd $P
S="ssh -i $HOME/piedad/.ssh/id_piedad -o BatchMode=yes"; R=${HUB:?export HUB=usuario@ip_de_la_PC_hub}
while pgrep -f "^python racer/tournament.py.*(t_final_ppo|t_known2)" >/dev/null; do sleep 60; done
clean() { sed 's/np.float64(\([^)]*\))/\1/g'; }
{
 echo "=== t_final_ppo (20 pistas, --seeds 3 --rng-seed 789, 450 s, PC4) ==="
 python $L/known.py $L/t_final_ppo/results.json ppo_a_u04600,ppo_b_u3000,ppo_c_u05000 | clean
 python $L/matrix.py $L/t_final_ppo/results.json student5a,ppo_a_u04600,ppo_b_u3000,ppo_c_u05000
 echo; echo "=== t_known2 (20 pistas, --seeds 3 --rng-seed 91, 450 s, PC4) ==="
 python $L/known.py $L/t_known2/results.json ft5a_c2,ft5a_p2,student4 | clean
} > $L/WINNER_report.txt 2>&1
W=$(python $L/pick_winner.py $L/t_final_ppo/results.json 2>>$L/WINNER_report.txt)
echo "WINNER=$W" | tee -a $L/WINNER_report.txt
[ -n "$W" ] && [ -f runs/$W/model.pt ] || { echo "NO WINNER, abort"; exit 1; }
echo "$W" > $L/WINNER.txt
rsync -a -e "$S" $L/WINNER_report.txt $L/WINNER.txt $R:piedad/hub/ && $S $R 'cat ~/piedad/hub/WINNER.txt' || echo "HUB COPY FAILED"
[ -e runs/ppo2_c ] && { echo "runs/ppo2_c exists, abort"; exit 1; }
md5sum runs/$W/model.pt
setsid python racer/ppo.py --init runs/$W/model.pt --out runs/ppo2_c/model.pt --envs 12 --hours 10 --seed 12 --kl 0.05 > $L/ppo2_c.out 2>&1 &
PPID2=$!
while kill -0 $PPID2 2>/dev/null; do
  a=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
  if [ "$a" -lt 3 ]; then echo "$(date) LOWDISK ${a}G -> stopping ppo2_c (pid $PPID2)" | tee -a $L/ppo2_c.out; kill -TERM -- -$PPID2; break; fi
  sleep 120
done
wait $PPID2; echo "PPO2 EXIT=$? $(date)" | tee -a $L/ppo2_c.out
