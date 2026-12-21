#!/bin/sh
# Fast-forward source and build both gfx906 engines. Never selects or restarts a service.
set -eu
cd "$(dirname "$0")"
# Parse the complete function before git pull can update this file.
main() {
  update_build=build-gfx906
  update_jobs=2
  update_config=
  update_fetch=1
  while [ "$#" -gt 0 ]; do
    case "$1" in
      --build-dir|--jobs|--config)
        if [ "$#" -lt 2 ] || [ -z "$2" ]; then
          echo "Missing value for $1" >&2; return 2
        fi
        case "$1" in
          --build-dir) update_build=$2 ;;
          --jobs) update_jobs=$2 ;;
          --config) update_config=$2 ;;
        esac
        shift 2 ;;
      --no-fetch) update_fetch=0; shift ;;
      --help|-h)
        echo 'Usage: ./update.sh [--build-dir DIR] [--jobs N] [--no-fetch] [--config FILE] [-- CMAKE_ARGS...]'
        return 0 ;;
      --) shift; break ;;
      *) echo "Unknown option: $1 (see --help)" >&2; return 2 ;;
    esac
  done
  case "$update_jobs" in
    ''|*[!0-9]*) echo '--jobs must be a positive integer' >&2; return 2 ;;
  esac
  if [ "$update_jobs" -eq 0 ]; then
    echo '--jobs must be a positive integer' >&2; return 2
  fi
  if [ "$update_fetch" -eq 1 ]; then
    git rev-parse --is-inside-work-tree >/dev/null
    if ! git diff --quiet || ! git diff --cached --quiet; then
      echo 'Tracked source changes present; commit them or use --no-fetch for an explicit local build.' >&2
      return 1
    fi
    git pull --ff-only
  fi
  cmake "$@" -S . -B "$update_build" \
    -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 -DSTRATA_NATIVE_EXPERTS=ON
  cmake --build "$update_build" --target strata strata-poly --parallel "$update_jobs"
  if [ -n "$update_config" ]; then
    sh ./setup.sh validate "$update_config"
  fi
}
main "$@"
