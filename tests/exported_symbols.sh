#!/bin/bash
# Verify that _C.so exports no protobuf or abseil symbol and still exports its API.
# _C.so links protobuf and abseil statically. When it exports them, another protobuf
# in the process (for example the one of NIXL) shares STB_GNU_UNIQUE objects with it
# and crashes. See _C.lds.
set -euo pipefail

SO_PATH="${1:?Usage: $0 <path-to-_C.so>}"

DEFINED=$(nm -D --defined-only "$SO_PATH" | awk '{print $3}')

HIDDEN='6google8protobuf|4absl|^Absl|^descriptor_table_google_|^utf8_range_'
LEAKED=$(grep -E "$HIDDEN" <<<"$DEFINED" || true)
if [ -n "$LEAKED" ]; then
    echo "FAIL: _C.so exports $(wc -l <<<"$LEAKED") protobuf or abseil symbols, for example:"
    head -5 <<<"$LEAKED"
    exit 1
fi

# The Python extension entry point, and MLIR symbols that torch_mlir loads from _C.so.
REQUIRED=(
    "PyInit__C"
    "mlirRegisterAllPasses"
    "torchMlirRegisterAllPasses"
    "mlirGetDialectHandle__torch__"
    "_ZN4mlir11MLIRContext13getDiagEngineEv"
)
for sym in "${REQUIRED[@]}"; do
    if ! grep -qx "$sym" <<<"$DEFINED"; then
        echo "FAIL: _C.so does not export $sym."
        exit 1
    fi
done

echo "PASS: _C.so exports no protobuf or abseil symbol and exports its API."
