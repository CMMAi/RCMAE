#!/bin/bash
# Node memory monitor for Slurm jobs. Source this file from a job script:
#   source jobs/mem_monitor.sh
#   start_mem_monitor <log file>
#   ... python train.py ...
#   stop_mem_monitor
# Every 60 s it appends one line: node used memory (total - available), percent,
# and the summed RSS of this user's processes. At >= 85 % it tags the line with
# WARNING and also writes a MEMWARN line to stderr (cerr file), so a grep finds it.
# It only logs; it never stops the training.

MEM_WARN_PCT=${MEM_WARN_PCT:-85}

start_mem_monitor() {
    local log="$1"
    (
        while true; do
            read -r total avail <<< "$(free -m | awk '/^Mem:/{print $2, $7}')"
            used=$((total - avail))
            pct=$(awk -v u="$used" -v t="$total" 'BEGIN { printf "%.1f", 100 * u / t }')
            rss=$(ps -o rss= -u "$USER" | awk '{ s += $1 } END { printf "%d", s / 1024 }')
            flag=""
            if awk -v p="$pct" -v w="$MEM_WARN_PCT" 'BEGIN { exit !(p >= w) }'; then
                flag="  WARNING >= ${MEM_WARN_PCT}%"
                echo "MEMWARN $(date '+%F %T') $(hostname) used=${used}MiB pct=${pct}%" >&2
            fi
            echo "$(date '+%F %T') $(hostname) used=${used}MiB total=${total}MiB pct=${pct}% user_rss=${rss}MiB${flag}" >> "$log"
            sleep 60
        done
    ) &
    MEM_MON_PID=$!
}

stop_mem_monitor() {
    if [ -n "$MEM_MON_PID" ]; then
        kill "$MEM_MON_PID" 2>/dev/null
    fi
}
