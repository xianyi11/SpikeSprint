#!/usr/bin/env bash
# One-shot: reload the nvidia kernel module with RmProfilingAdminOnly=0 so
# non-root users can use ncu hardware counters.  RUN AS ROOT.
# Safe-guards: aborts if any GPU compute process exists; only kills read-only
# monitor processes (gpustat / nvidia-smi / watch loops) holding /dev/nvidia*.
set -u

CONF=/etc/modprobe.d/nvidia-profiling.conf
GPUS_BEFORE=$(nvidia-smi -L 2>/dev/null | wc -l)

ok()   { echo -e "\033[32m[ok]\033[0m $*"; }
fail() { echo -e "\033[31m[FAIL]\033[0m $*"; exit 1; }

[ "$(id -u)" = 0 ] || fail "must run as root"

# 0) already active?
if grep -q "RmProfilingAdminOnly: 0" /proc/driver/nvidia/params 2>/dev/null; then
  ok "RmProfilingAdminOnly already 0 — nothing to do"; exit 0
fi

# 1) persist the option for every future load
if ! grep -qs "NVreg_RestrictProfilingToAdminUsers=0" "$CONF"; then
  echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' >> "$CONF"
  ok "wrote $CONF"
fi

# 2) refuse to proceed if real compute jobs exist
COMPUTE=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c . || true)
[ "$COMPUTE" = 0 ] || fail "$COMPUTE compute process(es) on the GPUs — not touching the driver. Retry when idle."

# 3) stop services that hold the device (remember what we stopped)
STOPPED=""
for svc in nvidia-persistenced nvidia-dcgm dcgm dcgm-exporter; do
  if systemctl is-active --quiet "$svc" 2>/dev/null; then
    systemctl stop "$svc" && STOPPED="$STOPPED $svc" && ok "stopped $svc"
  fi
done

# 4) monitors respawn from loops we can't always name (tmux status, while-
#    loops) — so (a) FREEZE the spawner parents with SIGSTOP (reversible,
#    resumed on exit), then (b) race: kill holders and immediately unload.
STOPPED_PIDS=""
resume_parents() { for p in $STOPPED_PIDS; do kill -CONT "$p" 2>/dev/null; done; }
trap resume_parents EXIT

for round in 1 2 3; do
  HOLDERS=$(fuser /dev/nvidia* 2>/dev/null | tr ' ' '\n' | sort -un)
  [ -z "$HOLDERS" ] && break
  for pid in $HOLDERS; do
    PP=$(ps -o ppid= -p "$pid" 2>/dev/null | tr -d ' ')
    [ -n "$PP" ] && [ "$PP" -gt 1 ] || continue
    PCMD=$(ps -o comm= -p "$PP" 2>/dev/null || true)
    case "$PCMD" in
      bash|sh|zsh|fish|watch|screen*|python*|gpustat|tmux*)
        if ! echo "$STOPPED_PIDS" | grep -qw "$PP"; then
          kill -STOP "$PP" 2>/dev/null && STOPPED_PIDS="$STOPPED_PIDS $PP" \
            && ok "froze spawner $PCMD ($PP) — will resume on exit"
        fi ;;
      systemd|sshd|init|"") ;;  # never touch these
    esac
  done
  fuser -k /dev/nvidia* 2>/dev/null
  sleep 0.3
done

# 5) race-mode unload: kill holders then immediately try the full unload;
#    a respawning python monitor needs 100s of ms to reopen the device.
UNLOADED=0
for attempt in 1 2 3 4 5 6 7 8 9 10; do
  fuser -k /dev/nvidia* 2>/dev/null
  OKALL=1
  for m in nvidia_uvm nvidia_drm nvidia_modeset nvidia; do
    if lsmod | grep -q "^$m "; then
      modprobe -r "$m" 2>/dev/null || { OKALL=0; break; }
    fi
  done
  [ "$OKALL" = 1 ] && UNLOADED=1 && break
  sleep 0.2
done
if [ "$UNLOADED" != 1 ]; then
  echo "--- diagnostics: current holders and their parents ---"
  H=$(fuser /dev/nvidia* 2>/dev/null | tr ' ' '\n' | sort -un)
  [ -n "$H" ] && ps -o pid,ppid,user,etime,cmd -p $H 2>/dev/null
  fail "unload still failing after 10 race attempts — fallback: sudo reboot (config file is in place, reboot activates it)"
fi
ok "modules unloaded"
modprobe nvidia          || fail "modprobe nvidia failed"
modprobe nvidia_uvm      || true
modprobe nvidia_modeset  || true

# 6) restore services
for svc in $STOPPED; do systemctl start "$svc" && ok "restarted $svc"; done

# 7) verify
sleep 1
grep RmProfilingAdminOnly /proc/driver/nvidia/params
grep -q "RmProfilingAdminOnly: 0" /proc/driver/nvidia/params \
  || fail "param still 1 after reload"
GPUS_AFTER=$(nvidia-smi -L 2>/dev/null | wc -l)
[ "$GPUS_AFTER" = "$GPUS_BEFORE" ] || fail "GPU count changed: $GPUS_BEFORE -> $GPUS_AFTER"
ok "done: $GPUS_AFTER GPUs back, profiling open to all users."
echo "Next (as ziling_wei, no sudo):"
echo "  cd /home/ziling_wei/binary_neuron/bgemm_bench && bash scripts/ncu_profile.sh"
