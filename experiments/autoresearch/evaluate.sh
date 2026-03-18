#!/bin/bash
# FIXED EVALUATOR — do NOT modify this file.
# Runs REAL Informer GC at GPT-2 small dims (d=768, 12 layers, 12 heads,
# mlp=3072, vocab=50257, Q8.8). Measures actual gate counts and communication.
#
# Returns: exit 0 with "TOTAL_COMM_GB TOTAL_PROJ_GATES" on stdout, exit 1 on failure.
set -e
cd /Users/rbkv2/src/garbledGPT/rust

# 1. Correctness check: all non-ignored tests must pass
if ! cargo test -p garbledgpt-gc --release --quiet 2>/dev/null; then
    echo "CRASH: tests failed" >&2
    exit 1
fi

# 2. Run the real Informer evaluator (~15s in release mode)
OUTPUT=$(cargo test -p garbledgpt-gc --release -- --ignored autoresearch_evaluator --nocapture 2>&1)

# 3. Extract metrics from actual Informer output
TOTAL_COMM_GB=$(echo "$OUTPUT" | grep "^TOTAL communication:" | grep -oE '[0-9]+\.[0-9]+')
TOTAL_PROJ_GATES=$(echo "$OUTPUT" | grep "^TOTAL proj gates:" | grep -oE '[0-9]+')

if [ -z "$TOTAL_COMM_GB" ] || [ -z "$TOTAL_PROJ_GATES" ]; then
    echo "CRASH: could not extract metrics" >&2
    echo "$OUTPUT" | tail -20 >&2
    exit 1
fi

echo "${TOTAL_COMM_GB}"
