#!/usr/bin/env bash

# Environment names allowed to cross from the vendor setup subprocess into the
# probe runner. Values are transferred as NUL-delimited data, never as shell.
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
  local setvars="${PROBE_HPCKIT_SETVARS:-/work_ssd/software/HPCKit/26.0.RC1/setvars.sh}"
  local root="${PROBE_HPCKIT_ROOT:-/work_ssd/software/soft/tool/hpckit/2026.0.RC1/HPCKit/26.0.RC1}"
  local modulefile_root="${PROBE_MODULEFILE_ROOT:-/work_ssd/software/modulefile/modules}"
  if [[ ! -r "${setvars}" ]]; then
    printf 'probe error: HPCKit setvars is unreadable: %s\n' "${setvars}" >&2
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
  python_command="${PROBE_PYTHON:-python3}"
  (
    set +e
    module purge
    status=$?
    if (( status != 0 )); then
      printf 'probe error: module purge failed with exit %s\n' "${status}" >&2
      exit "${status}"
    fi
    module use "${modulefile_root}"
    status=$?
    if (( status != 0 )); then
      printf 'probe error: module use failed with exit %s\n' "${status}" >&2
      exit "${status}"
    fi
    module load cmake
    status=$?
    if (( status != 0 )); then
      printf 'probe error: module load cmake failed with exit %s\n' "${status}" >&2
      exit "${status}"
    fi
    set +u
    # shellcheck disable=SC1090
    source "${setvars}"
    status=$?
    if (( status != 0 )); then
      printf 'probe error: HPCKit setvars failed with exit %s: %s\n' \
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
    if [[ -n "${PROBE_KML_ROOT:-}" ]]; then
      export KML_ROOT="${PROBE_KML_ROOT}"
    fi
    if [[ -n "${PROBE_KML_BLAS_THREAD_TYPE:-}" ]]; then
      export KML_BLAS_THREAD_TYPE="${PROBE_KML_BLAS_THREAD_TYPE}"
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
      printf 'probe error: rejected non-whitelisted environment name: %s\n' "${key}" >&2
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
    printf 'probe error: incomplete site environment snapshot\n' >&2
    return 1
  fi
}

_lingsheng_resolve_command() {
  local requested="${1-}"
  [[ -n "${requested}" ]] || return 0
  command -v -- "${requested}" 2>/dev/null || true
}

# Write only qualification-relevant environment evidence. This is JSON data,
# not a sourceable environment file.
write_lingsheng_environment_snapshot() {
  local output="${1:?output path is required}"
  local python_command="${PROBE_PYTHON:-python3}"
  local setvars="${PROBE_HPCKIT_SETVARS:-/work_ssd/software/HPCKit/26.0.RC1/setvars.sh}"
  local modulefile_root="${PROBE_MODULEFILE_ROOT:-/work_ssd/software/modulefile/modules}"
  local cc cxx mpicc mpicxx mpiexec
  cc="$(_lingsheng_resolve_command "${CC:-cc}")"
  cxx="$(_lingsheng_resolve_command "${CXX:-c++}")"
  mpicc="$(_lingsheng_resolve_command "${MPICC:-mpicc}")"
  mpicxx="$(_lingsheng_resolve_command "${MPICXX:-mpicxx}")"
  mpiexec="$(_lingsheng_resolve_command "${MPIEXEC:-mpirun}")"
  "${python_command}" -B - "${output}" "${HPCKIT_ROOT:-}" \
    "${setvars}" "${modulefile_root}" \
    "${cc}" "${cxx}" "${mpicc}" "${mpicxx}" "${mpiexec}" \
    "${LD_LIBRARY_PATH:-}" "${LIBRARY_PATH:-}" "${CPATH:-}" \
    "${CPLUS_INCLUDE_PATH:-}" "${C_INCLUDE_PATH:-}" \
    "${PKG_CONFIG_PATH:-}" "${CMAKE_PREFIX_PATH:-}" \
    "${OPAL_PREFIX:-}" "${KML_ROOT:-}" "${KML_BLAS_THREAD_TYPE:-}" <<'PY'
import json
import os
import pathlib
import sys

output = pathlib.Path(sys.argv[1])
def _paired_fields(names, values):
    if len(names) != len(values):
        raise SystemExit("internal environment snapshot argument mismatch")
    return dict(zip(names, values))

document = {
    "hpckit_root": sys.argv[2],
    "hpckit_setvars": sys.argv[3],
    "modulefile_root": sys.argv[4],
    "resolved_commands": _paired_fields(
        ("cc", "cxx", "mpicc", "mpicxx", "mpiexec"), sys.argv[5:10]
    ),
    "library_search_paths": _paired_fields(
        (
            "ld_library_path", "library_path", "cpath", "cplus_include_path",
            "c_include_path", "pkg_config_path", "cmake_prefix_path",
        ),
        sys.argv[10:17],
    ),
    "opal_prefix": sys.argv[17],
    "kml_root": sys.argv[18],
    "kml_blas_thread_type": sys.argv[19],
}
flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
descriptor = os.open(output, flags, 0o600)
with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
    json.dump(document, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
    stream.write("\n")
PY
}
