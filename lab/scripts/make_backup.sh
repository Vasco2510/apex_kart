#!/bin/bash
# Rebuilds ~/piedad/backup_pc4/pc4_progress.tar: writes .tmp, verifies it, then mv over the old one (one copy only).
# Skips (and logs BACKUP SKIPPED LOWDISK) if predicted free space after writing the .tmp would be < 4 GB.
set -eu
P=~/piedad/ProyectoDeepLearning; B=~/piedad/backup_pc4; cd ~/piedad
rm -f $B/pc4_progress.tar.tmp
L=(); for d in student5a student4 ppo2_c $(cd $P/runs && ls -d ppo2_c_u* 2>/dev/null) ppo_c ppo_c_u02600 ppo_c_u05000 ppo_a_u04600 ppo_b_u3000 loo_a loo_b loo_c loo_d loo_e full_e ft5a_color ft5a_c2 ft5a_p2; do
  [ -e $P/runs/$d ] && L+=("ProyectoDeepLearning/runs/$d"); done
SRC=("${L[@]}" ProyectoDeepLearning/racer ProyectoDeepLearning/submission ProyectoDeepLearning/MarioCar ProyectoDeepLearning/CLAUDE.md toolkit_nuevo runs_lab backup_pc4/RESUME.md backup_pc4/REPLICAR.md backup_pc4/setup_new_pc.sh backup_pc4/ppo_orig_ee561db3.py)
need=$(du -sc -BM --exclude=__pycache__ "${SRC[@]}" | tail -1 | tr -dc 0-9)
avail=$(df --output=avail -BM / | tail -1 | tr -dc 0-9)
pred=$((avail - need - 100))
if [ "$pred" -lt 4096 ]; then echo "$(date) BACKUP SKIPPED LOWDISK: free ${avail}M, need ${need}M, predicted ${pred}M < 4096M"; exit 2; fi
tar --exclude=__pycache__ -cf $B/pc4_progress.tar.tmp "${SRC[@]}"
tar -tf $B/pc4_progress.tar.tmp >/dev/null && tar -xOf $B/pc4_progress.tar.tmp >/dev/null || { echo "$(date) BACKUP VERIFY FAILED"; rm -f $B/pc4_progress.tar.tmp; exit 3; }
mv $B/pc4_progress.tar.tmp $B/pc4_progress.tar
( cd ~/piedad && md5sum backup_pc4/pc4_progress.tar ) > $B/pc4_progress.tar.md5
tar -tvf $B/pc4_progress.tar | awk '{print $3, $6}' > $B/pc4_progress.contents.txt
echo "$(date) backup ok $(du -h $B/pc4_progress.tar | cut -f1), free after $(df -h --output=avail / | tail -1)"; cat $B/pc4_progress.tar.md5
