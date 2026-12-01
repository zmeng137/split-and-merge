#!/usr/bin/env bash

# Environment names allowed to cross from the vendor setup subprocess into the
# SAM runner. Values are transferred as NUL-delimited data, never as shell.
_lingsheng_site_environment_names() {
  printf '%s\n' \
    HPCKIT_ROOT PATH LD_LIBRARY_PATH LIBRARY_PATH CPATH CPLUS_INCLUDE_PATH \
    C_INCLUDE_PATH PKG_CONFIG_PATH CMAKE_PREFIX_PATH CC CXX MPICC MPICXX MPIEXEC \
    OPAL_PREFIX KML_ROOT KML_BLAS_THREAD_TYPE KML_BLAS_NUM_THREADS
}

# Load HPCKit in an isolated shell, then import only the fixed environment
# whitelist into the current runner shell. Arbitrary vendor shell state,
# functions, aliases, and unrelated variables cannot escape the subprocess.
load_lingsheng_site_env() {
  local setvars="${SAM_HPCKIT_SETVARS:-/work_ssd/software/HPCKit/26.0.RC1/setvars.sh}"
  local root="${SAM_HPCKIT_ROOT:-/work_ssd/software/soft/tool/hpckit/2026.0.RC1/HPCKit/26.0.RC1}"
  local modulefile_root="${SAM_MODULEFILE_ROOT:-/work_ssd/software/modulefile/modules}"
  if [[ ! -r "${setvars}" ]]; then
    printf 'site error: HPCKit setvars is unreadable: %s\n' "${setvars}" >&2
    return 1
  fi

  local snapshot python_command status key value imported=0 name
  local -a environment_names
  local -A allowed_names=()
  mapfile -t environment_names < <(_lingsheng_site_environment_names)
  for name in "${environment_names[@]}"; do
    allowed_names["${name}"]=1
  done
  snapshot="$(mktemp)" || return
  chmod 600 "${snapshot}"
  python_command="${SAM_PYTHON:-python3}"
  (
    set +e
    set +u
    # shellcheck disable=SC1090
    source "${setvars}"
    status=$?
    if (( status != 0 )); then
      printf 'site error: HPCKit setvars failed with exit %s: %s\n' \
        "${status}" "${setvars}" >&2
      exit "${status}"
    fi
    export HPCKIT_ROOT="${root}"
    mpicxx_entry="$(command -v mpicxx 2>/dev/null || true)"
    if [[ -n "${mpicxx_entry}" ]]; then
      hmpi_prefix="$(cd -P -- "$(dirname -- "${mpicxx_entry}")/.." && pwd -P)"
      if [[ -r "${hmpi_prefix}/share/openmpi/mpicxx-wrapper-data.txt" ]]; then
        export OPAL_PREFIX="${hmpi_prefix}"
      fi
    fi
    if [[ -n "${SAM_KML_ROOT:-}" ]]; then
      export KML_ROOT="${SAM_KML_ROOT}"
    fi
    if [[ -n "${SAM_KML_BLAS_THREAD_TYPE:-}" ]]; then
      export KML_BLAS_THREAD_TYPE="${SAM_KML_BLAS_THREAD_TYPE}"
    fi
    export LD_LIBRARY_PATH="${HPCKIT_ROOT}/compiler/gcc/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    "${python_command}" -B - "${snapshot}" "${environment_names[@]}" <<'PY'
import json
import os
import pathlib
import sys

names = sys.argv[2:]
pathlib.Path(sys.argv[1]).write_text(
    json.dumps({name: os.environ.get(name, "") for name in names}, sort_keys=True),
    encoding="utf-8",
)
PY
  )
  status=$?
  if (( status != 0 )); then
    rm -f -- "${snapshot}"
    return "${status}"
  fi

  if ! "${python_command}" -B - "${snapshot}" "${environment_names[@]}" <<'PY'
import json
import pathlib
import sys

document = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
expected = sys.argv[2:]
if (
    len(expected) != len(set(expected))
    or set(document) != set(expected)
    or any(not isinstance(value, str) for value in document.values())
):
    raise SystemExit("invalid site environment snapshot")
PY
  then
    rm -f -- "${snapshot}"
    return 1
  fi

  while IFS= read -r -d '' key && IFS= read -r -d '' value; do
    if [[ -z "${allowed_names[${key}]+present}" ]]; then
      printf 'site error: rejected non-whitelisted environment name: %s\n' "${key}" >&2
      rm -f -- "${snapshot}"
      return 1
    fi
    printf -v "${key}" '%s' "${value}"
    export "${key}"
    imported=$(( imported + 1 ))
  done < <("${python_command}" -B - "${snapshot}" <<'PY'
import json
import pathlib
import sys

document = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
for name in sorted(document):
    sys.stdout.buffer.write(name.encode("utf-8") + b"\0")
    sys.stdout.buffer.write(document[name].encode("utf-8") + b"\0")
PY
  )
  rm -f -- "${snapshot}"
  if (( imported != ${#environment_names[@]} )); then
    printf 'site error: incomplete site environment snapshot\n' >&2
    return 1
  fi
}
