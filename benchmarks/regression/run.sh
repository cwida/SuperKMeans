#!/usr/bin/env bash
# Usage: run.sh <base-src> [compare.py args...]
# Builds the regression benchmarks against <base-src> and against this checkout, then compares them.
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <base-src> [compare.py args...]" >&2
    exit 2
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PR_SRC=$(cd "$SCRIPT_DIR/../.." && pwd)
BASE_SRC=$(cd "$1" && pwd)
shift
BUILD_DIR=${REGRESSION_BUILD_DIR:-build-regression}
DATA_DIR=${REGRESSION_DATA_DIR:-$BUILD_DIR/data}
PYTHON=${PYTHON:-python3}
CMAKE_ARGS=${REGRESSION_CMAKE_ARGS:-}

build() {
    cmake -S "$SCRIPT_DIR" -B "$BUILD_DIR/$1" -Wno-dev -DCMAKE_BUILD_TYPE=Release \
        -DSUPERKMEANS_SOURCE_DIR="$2" -DSKMEANS_SKIP_FFTW=ON $CMAKE_ARGS &&
        cmake --build "$BUILD_DIR/$1" --parallel
}

build pr "$PR_SRC"
BASE_ARGS=()
if build base "$BASE_SRC"; then
    BASE_ARGS=(--base "$BUILD_DIR/base/regression_benchmarks")
else
    echo "The regression benchmarks do not build against $BASE_SRC" >&2
fi

"$BUILD_DIR/pr/regression_benchmarks" generate "$DATA_DIR"
exec "$PYTHON" "$SCRIPT_DIR/compare.py" ${BASE_ARGS[@]+"${BASE_ARGS[@]}"} \
    --pr "$BUILD_DIR/pr/regression_benchmarks" --data "$DATA_DIR" "$@"
