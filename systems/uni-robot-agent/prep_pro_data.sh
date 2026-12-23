#!/usr/bin/env bash
# 把 ORA 已下载的 LIBERO-PRO 扰动数据（8 个套件的 bddl 和 init 文件）复制进 uni-robot-agent 用的 LIBERO-PRO 检出。
# 只复制、不覆盖（cp -n），复制后检查：不是 LFS 指针文件、检出里受版本管理的文件没有被改动。
set -euo pipefail
URA=~/agent_ws/stage5/ura
LP=$URA/LIBERO-PRO/libero/libero
DATA=$(find ~/.local/share/ora -maxdepth 5 -type d -name 'LIBERO-Pro-data' | head -1)
[ -n "$DATA" ] || { echo "找不到 ORA 的 LIBERO-Pro-data"; exit 1; }
echo "数据来源: $DATA"

for s in libero_spatial libero_object libero_goal libero_10; do
  for v in swap task; do
    d=${s}_$v
    for kind in bddl_files init_files; do
      if [ -e "$LP/$kind/$d" ]; then echo "已存在，跳过: $kind/$d"; continue; fi
      cp -rn "$DATA/$kind/$d" "$LP/$kind/"
      echo "已复制: $kind/$d ($(ls "$LP/$kind/$d" | wc -l) 个文件)"
    done
  done
done

# LFS 指针文件只有一百多字节，开头是 "version https://git-lfs"
if grep -rl --include='*' -m1 '^version https://git-lfs' "$LP"/init_files/*_swap "$LP"/init_files/*_task 2>/dev/null | head -3 | grep -q .; then
  echo "警告：init 文件里有 LFS 指针，不是真数据"; exit 2
fi
echo "init 文件检查：不是 LFS 指针"

n=$(git -C "$URA/LIBERO-PRO" status --porcelain --untracked-files=no | wc -l)
echo "受版本管理的改动行数: $n（必须是 0）"
[ "$n" -eq 0 ] || exit 3
