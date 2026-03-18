#!/bin/bash
# Autoresearch-style optimization loop for garbledGPT
# Adapted from Karpathy's autoresearch methodology
#
# Metric: total communication bytes (from per-op optimal Informer)
# Correctness: cargo test must pass
# Method: try parameter changes, keep if metric improves

set -e
cd /Users/rbkv2/src/garbledGPT/rust

RESULTS_FILE="../experiments/autoresearch/results.tsv"
BASELINE_COMM=0

echo -e "experiment\tcomm_gb\tproj_gates\tstatus\tdescription" > "$RESULTS_FILE"

run_experiment() {
    local desc="$1"
    local exp_num="$2"

    echo "=== Experiment $exp_num: $desc ==="

    # Check correctness first (fast)
    if ! cargo test -p garbledgpt-gc 2>&1 | grep -q "test result: ok"; then
        echo "  CRASH: tests failed"
        echo -e "$exp_num\t0\t0\tcrash\t$desc" >> "$RESULTS_FILE"
        return 1
    fi

    # Run the benchmark
    local output
    output=$(cargo run -p garbledgpt-bench --release -- gc-model-optimal 2>&1)

    # Extract metrics
    local comm_gb
    comm_gb=$(echo "$output" | grep "Per-op optimal:" | grep -oE '[0-9]+\.[0-9]+ GB' | head -1 | awk '{print $1}')
    local proj_gates
    proj_gates=$(echo "$output" | grep "FULL MODEL" | grep -oE '[0-9]+\.[0-9]+B' | head -1)

    if [ -z "$comm_gb" ]; then
        echo "  CRASH: could not extract metrics"
        echo -e "$exp_num\t0\t0\tcrash\t$desc" >> "$RESULTS_FILE"
        return 1
    fi

    echo "  comm=$comm_gb GB, proj=$proj_gates gates"
    echo -e "$exp_num\t$comm_gb\t$proj_gates\tkeep\t$desc" >> "$RESULTS_FILE"
}

echo "Running baseline..."
run_experiment "baseline (degree-2 GELU, L=1 skip, per-op CRT)" 0

echo ""
echo "Autoresearch complete. Results in $RESULTS_FILE"
