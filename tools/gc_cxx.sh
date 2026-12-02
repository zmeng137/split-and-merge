#!/bin/sh
# mpicxx wrapper for dead-function analysis (used by tools/dead_functions.py).
# Compiles put every function in its own section; links garbage-collect
# unused sections and log, per output binary, the linked objects and the
# sections the linker removed. Logs go to $SAM_GC_LOG_DIR.
set -eu
: "${SAM_GC_LOG_DIR:?}"
link=1
out=
prev=
for arg in "$@"; do
  [ "$arg" = -c ] && link=0
  [ "$prev" = -o ] && out=$arg
  prev=$arg
done
if [ "$link" = 0 ]; then
  # -O0 -fno-inline: every call goes through a real symbol, so section
  # liveness after --gc-sections equals actual use (inlining would hide calls).
  exec mpicxx "$@" -ffunction-sections -fdata-sections -O0 -fno-inline
fi
name=$(printf '%s' "$out" | tr '/.' '__')
mkdir -p "$SAM_GC_LOG_DIR"
for arg in "$@"; do
  case $arg in *.o) printf '%s\n' "$(cd "$(dirname "$arg")" && pwd)/$(basename "$arg")" ;; esac
done > "$SAM_GC_LOG_DIR/$name.objects"
pwd > "$SAM_GC_LOG_DIR/$name.cwd"
mpicxx "$@" -Wl,--gc-sections -Wl,--print-gc-sections 2> "$SAM_GC_LOG_DIR/$name.gc" || {
  cat "$SAM_GC_LOG_DIR/$name.gc" >&2; exit 1; }
