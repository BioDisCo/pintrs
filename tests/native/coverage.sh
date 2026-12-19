#!/usr/bin/env bash
# Run from the repository root with the Python test environment active.
set -euo pipefail

export CARGO_TARGET_DIR="$PWD/target/native-coverage"
mkdir -p "$CARGO_TARGET_DIR"
host=$(rustc -vV | sed -n 's/^host: //p')
tools="$(rustc --print sysroot)/lib/rustlib/$host/bin"
if [[ ! -x "$tools/llvm-cov" ]]; then
    echo 'Install the matching LLVM tools with rustup component add llvm-tools-preview' >&2
    exit 1
fi

# Instrument only the library test binary, leaving dependencies unchanged.
binary=$(cargo rustc --profile test --lib --message-format=json -- -C instrument-coverage |
    python -c '
import json
import sys
artifacts = [e["executable"] for e in map(json.loads, sys.stdin)
             if e.get("executable") and e["target"]["name"] == "pintrs"]
[binary] = artifacts
print(binary)
')
report="$CARGO_TARGET_DIR/production"
LLVM_PROFILE_FILE="$report.profraw" "$binary" --quiet
"$tools/llvm-profdata" merge -sparse "$report.profraw" -o "$report.profdata"
"$tools/llvm-cov" export "$binary" -format=lcov -instr-profile="$report.profdata" src/*.rs > "$report.lcov"

# In this crate every inline test module follows the production definitions.
python - "$report.lcov" <<'PY'
import sys
from pathlib import Path

total = covered = 0
for record in Path(sys.argv[1]).read_text().split("end_of_record"):
    if not record.strip():
        continue
    source, *lines = record.strip().splitlines()
    path = Path(source.removeprefix("SF:"))
    code = path.read_text().splitlines()
    end = code.index("#[cfg(test)]") if "#[cfg(test)]" in code else len(code)
    counts = [int(hits) for line in lines if line.startswith("DA:")
              for n, hits, *_ in [line[3:].split(",")] if int(n) <= end]
    hits = sum(count > 0 for count in counts)
    total += len(counts)
    covered += hits
    print(f"{path.name:24} {hits:4}/{len(counts):4} {hits/len(counts):7.2%}")
print(f"{'Total':24} {covered:4}/{total:4} {covered/total:7.2%}")
PY
