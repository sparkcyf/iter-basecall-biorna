#!/usr/bin/env bash
# ============================================================================
# Simplified Iterative Labeling Pipeline for Bonito v1.1.0
#
# Single-step per round (no 3-step sampling).
# For 3-step sampling, use sr_iterative_labelling.sh.
#
# Usage:
#   bash bonito_iterative_labeling.sh <raw_pod5_dir> <reference_fasta>
#
# Prerequisites:
#   - bonito v1.1.0 installed
#   - Python scripts sr_basecall.py, sr_io.py, pod5_shuffle.py in the same directory
#   - samtools
# ============================================================================

set -euo pipefail

RAW="${1:?Error: raw pod5 directory required as first argument}"
REFERENCE="${2:?Error: reference fasta required as second argument}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SR_BASECALL="${SCRIPT_DIR}/sr_basecall.py"
BONITO="${BONITO_CMD:-bonito}"

BASE_MODEL="rna004_130bps_hac@v5.0.0"

CHUNKS=5000
NUM_READS=20000
NUM_TEST_READS=50000
LR=5e-4
EPOCHS=9
TOTAL_ROUNDS=4

echo "============================================"
echo " Simplified Iterative Labeling (bonito v1.1.0)"
echo "============================================"
echo "Raw data:      ${RAW}"
echo "Reference:     ${REFERENCE}"
echo "Base model:    ${BASE_MODEL}"
echo "Rounds:        ${TOTAL_ROUNDS}"
echo "============================================"

basecall_ctc() {
    local model="$1"
    local output_bam="$2"
    local output_dir
    output_dir="$(dirname "${output_bam}")"
    mkdir -p "${output_dir}"

    python3 "${SR_BASECALL}" "${model}" "${RAW}" \
        --reference "${REFERENCE}" \
        --rna --recursive \
        --max-reads ${NUM_READS} \
        --chunksize 5000 \
        --save-ctc \
        --min-accuracy-save-ctc 0.8 \
        > "${output_bam}"
}

basecall_test() {
    local model="$1"
    local output_bam="$2"
    local output_dir
    output_dir="$(dirname "${output_bam}")"
    mkdir -p "${output_dir}"

    python3 "${SR_BASECALL}" "${model}" "${RAW}" \
        --reference "${REFERENCE}" \
        --rna --recursive \
        --max-reads ${NUM_TEST_READS} \
        --chunksize 8000 \
        > "${output_bam}"
}

sort_index_bam() {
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

# Baseline
echo ""
echo "========== Baseline Basecalling =========="
mkdir -p default/
python3 "${SR_BASECALL}" "${BASE_MODEL}" "${RAW}" \
    --reference "${REFERENCE}" --rna --recursive \
    --max-reads 200000 --chunksize 8000 \
    > default/basecalls.bam
sort_index_bam default/basecalls.bam

# Iterative rounds
PREV_MODEL="${BASE_MODEL}"

for ((i=0; i<TOTAL_ROUNDS; i++)); do
    ROUND="round${i}"
    mkdir -p "${ROUND}/test"

    echo ""
    echo "========== ${ROUND}: Basecalling with ${PREV_MODEL} =========="
    basecall_ctc "${PREV_MODEL}" "${ROUND}/basecalls.bam"

    echo "--- ${ROUND}: Training ---"
    train_step "${PREV_MODEL}" "${ROUND}" "${ROUND}/fine-tuned-model"

    echo "--- ${ROUND}: Test basecalling ---"
    basecall_test "${ROUND}/fine-tuned-model" "${ROUND}/test/basecalls.bam"
    sort_index_bam "${ROUND}/test/basecalls.bam"

    PREV_MODEL="${ROUND}/fine-tuned-model"
    echo "========== ${ROUND} Complete =========="
done

echo ""
echo "============================================"
echo " Iterative Labeling Complete"
echo " Final model: ${PREV_MODEL}"
echo "============================================"
