#!/usr/bin/env bash
# ============================================================================
# Iterative Labeling Pipeline for Bonito v1.1.0
#
# 3-step sampling strategy for short-read RNA:
#   Front (5') -> General (full) -> Tail (3')
#
# Usage:
#   bash sr_iterative_labelling.sh <raw_pod5_dir> <reference_fasta>
#
# Prerequisites:
#   - bonito v1.1.0 installed (`bonito` command available)
#   - Python scripts sr_basecall.py, sr_io.py, pod5_shuffle.py in the same directory
#   - samtools
#   - GPU with CUDA
# ============================================================================

set -euo pipefail

# ======================== Configuration ========================

RAW="${1:?Error: raw pod5 directory required as first argument}"
REFERENCE="${2:?Error: reference fasta required as second argument}"

# Paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SR_BASECALL="${SCRIPT_DIR}/sr_basecall.py"
BONITO="${BONITO_CMD:-bonito}"

# Base model for RNA004 (will be auto-downloaded by bonito if needed)
BASE_MODEL="rna004_130bps_hac@v5.0.0"

# Training hyperparameters
CHUNKS=5000          # number of training chunks per epoch
NUM_READS=20000      # reads for CTC training data generation
NUM_TEST_READS=50000 # reads for test basecalling
LR=5e-4              # learning rate
EPOCHS=3             # epochs per training step
TOTAL_ROUNDS=4       # total rounds (round0 to round3)

# Basecalling parameters
CHUNKSIZE_TRAIN=5000 # chunksize for CTC data generation
CHUNKSIZE_TEST=8000  # chunksize for test basecalling

echo "============================================"
echo " Iterative Labeling Pipeline (bonito v1.1.0)"
echo "============================================"
echo "Raw data:      ${RAW}"
echo "Reference:     ${REFERENCE}"
echo "Base model:    ${BASE_MODEL}"
echo "Rounds:        ${TOTAL_ROUNDS}"
echo "Train reads:   ${NUM_READS}"
echo "Chunks/epoch:  ${CHUNKS}"
echo "Learning rate: ${LR}"
echo "============================================"

# ======================== Helper Functions ========================

basecall_ctc() {
    # Generate CTC training data.
    # Args: model, output_bam, extra_flags (e.g. --chemo, --sr, or empty)
    local model="$1"
    local output_bam="$2"
    local extra_flags="${3:-}"

    local output_dir
    output_dir="$(dirname "${output_bam}")"
    mkdir -p "${output_dir}"

    python3 "${SR_BASECALL}" "${model}" "${RAW}" \
        --reference "${REFERENCE}" \
        --rna --recursive \
        --max-reads ${NUM_READS} \
        --chunksize ${CHUNKSIZE_TRAIN} \
        --save-ctc \
        --min-accuracy-save-ctc 0.8 \
        ${extra_flags} \
        > "${output_bam}"
}

basecall_test() {
    # Standard basecalling for evaluation (no CTC data).
    # Args: model, output_bam
    local model="$1"
    local output_bam="$2"

    local output_dir
    output_dir="$(dirname "${output_bam}")"
    mkdir -p "${output_dir}"

    python3 "${SR_BASECALL}" "${model}" "${RAW}" \
        --reference "${REFERENCE}" \
        --rna --recursive \
        --max-reads ${NUM_TEST_READS} \
        --chunksize ${CHUNKSIZE_TEST} \
        > "${output_bam}"
}

sort_index_bam() {
    # Sort and index a BAM file in place.
    # Args: input_bam
    local bam="$1"
    local dir
    dir="$(dirname "${bam}")"
    local base
    base="$(basename "${bam}" .bam)"

    samtools view -b "${bam}" > "${dir}/${base}.unsorted.bam"
    samtools sort "${dir}/${base}.unsorted.bam" -o "${dir}/${base}.sorted.bam"
    samtools index "${dir}/${base}.sorted.bam"
    rm -f "${dir}/${base}.unsorted.bam"
    mv "${dir}/${base}.sorted.bam" "${bam}"
    mv "${dir}/${base}.sorted.bam.bai" "${bam}.bai"
}

train_step() {
    # Fine-tune a model on CTC training data.
    # Args: pretrained_model, data_dir, output_model_dir
    local pretrained="$1"
    local data_dir="$2"
    local output_dir="$3"

    ${BONITO} train \
        --pretrained "${pretrained}" \
        --directory "${data_dir}" \
        --chunks ${CHUNKS} \
        --epochs ${EPOCHS} \
        --lr ${LR} \
        --force \
        "${output_dir}"
}

run_round() {
    # Run one complete round of the 3-step iterative labeling.
    # Args: round_name, pretrained_model (model from previous round)
    local round="$1"
    local prev_model="$2"

    echo ""
    echo "========== ${round}: 3-Step Sampling =========="

    # --- Step 1: Front (5' end) ---
    echo "--- ${round} Step 1/3: 5' end sampling (front) ---"
    basecall_ctc "${prev_model}" "${round}/front.bam" "--chemo"
    train_step "${prev_model}" "${round}" "${round}/front_model"

    # --- Step 2: General (full molecule) ---
    echo "--- ${round} Step 2/3: full molecule sampling (general) ---"
    basecall_ctc "${prev_model}" "${round}/general.bam" ""
    train_step "${round}/front_model" "${round}" "${round}/general_model"

    # --- Step 3: Tail (3' end) ---
    echo "--- ${round} Step 3/3: 3' end sampling (tail) ---"
    basecall_ctc "${prev_model}" "${round}/tail.bam" "--sr"
    train_step "${round}/general_model" "${round}" "${round}/fine-tuned-model"

    # --- Test evaluation ---
    echo "--- ${round}: Test basecalling with fine-tuned model ---"
    basecall_test "${round}/fine-tuned-model" "${round}/test/basecalls.bam"
    sort_index_bam "${round}/test/basecalls.bam"

    echo "========== ${round} Complete =========="
}

# ======================== Initial Baseline ========================

echo ""
echo "========== Baseline Basecalling =========="
mkdir -p default/
python3 "${SR_BASECALL}" "${BASE_MODEL}" "${RAW}" \
    --reference "${REFERENCE}" \
    --rna --recursive \
    --max-reads 200000 \
    --chunksize ${CHUNKSIZE_TEST} \
    > default/basecalls.bam
sort_index_bam default/basecalls.bam
echo "> Baseline basecalls saved to default/basecalls.bam"

# ======================== Iterative Rounds ========================

PREV_MODEL="${BASE_MODEL}"

for ((i=0; i<TOTAL_ROUNDS; i++)); do
    ROUND="round${i}"
    mkdir -p "${ROUND}/test"

    run_round "${ROUND}" "${PREV_MODEL}"

    PREV_MODEL="${ROUND}/fine-tuned-model"
done

echo ""
echo "============================================"
echo " Iterative Labeling Complete"
echo " Final model: ${PREV_MODEL}"
echo "============================================"
