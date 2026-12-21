#!/bin/sh
# Explicit model preparation; see docs/INSTALL.md. No package installation or server start.
set -eu
cd "$(dirname "$0")"
if [ -x .venv/bin/python ]; then
  setup_python=.venv/bin/python
else
  setup_python=python3
fi
if ! command -v "$setup_python" >/dev/null 2>&1; then
  echo "Python 3.10 or later is required; see docs/INSTALL.md." >&2
  exit 1
fi
"$setup_python" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else "Python 3.10 or later is required")'
exec "$setup_python" setup.py "$@"
