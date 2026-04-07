#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="$ROOT/build"
GOCACHE_DIR="${GOCACHE:-/tmp/wise-go-build-cache}"

mkdir -p "$OUT_DIR"
mkdir -p "$GOCACHE_DIR"
export GOCACHE="$GOCACHE_DIR"

case "$(uname -s)" in
  Linux)   LIB_NAME="libwise_lattigo_bindings.so" ;;
  Darwin)  LIB_NAME="libwise_lattigo_bindings.dylib" ;;
  MINGW*|MSYS*|CYGWIN*) LIB_NAME="wise_lattigo_bindings.dll" ;;
  *)
    echo "Unsupported platform: $(uname -s)" >&2
    exit 1
    ;;
esac

cd "$ROOT/lattigo_bindings"
go build -buildmode=c-shared -o "$OUT_DIR/$LIB_NAME" ./go
