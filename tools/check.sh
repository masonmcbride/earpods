#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
check_dir=$(mktemp -d /tmp/earpods-check.XXXXXX)
trap 'rm -rf "$check_dir"' EXIT HUP INT TERM
cmake -S . -B "$check_dir" -DCMAKE_CXX_COMPILER="${CXX:-g++}" -DCMAKE_BUILD_TYPE=Debug
cmake --build "$check_dir"
ctest --test-dir "$check_dir" --output-on-failure
