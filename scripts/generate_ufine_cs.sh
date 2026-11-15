#!/usr/bin/env bash
#
# Generate multilingual code-switch augmentation files for UFineBench.
#
# Usage:
#   ./scripts/generate_ufine_cs.sh

set -euo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    cat <<'EOF'
Usage: ./scripts/generate_ufine_cs.sh

Generate offline multilingual code-switching training variants (en, ch, de, fr)
for UFineBench using tools/offline_code_switch.py.

Environment variables:
  INPUT_DIR     Directory containing train_reid_{en,ch,de,fr}.json (default: data/UFineBench/annos)
  OUTPUT_DIR    Output directory for train_reid_{en,ch,de,fr}_cs.json (default: data/UFineBench/code_switch)
  DEVICE        Compute device passed to M2M100 (default: cuda:0)
  NUM_VARIANTS  Augmented variants per caption (default: 2)
  SEED          Random seed (default: 42)
  PYTHON_BIN    Python executable (default: python)
EOF
    exit 0
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

INPUT_DIR="${INPUT_DIR:-data/UFineBench/annos}"
OUTPUT_DIR="${OUTPUT_DIR:-data/UFineBench/code_switch}"
DEVICE="${DEVICE:-cuda:0}"
NUM_VARIANTS="${NUM_VARIANTS:-2}"
SEED="${SEED:-42}"

LANGUAGES=("en" "ch" "de" "fr")

mkdir -p "$OUTPUT_DIR"

echo "========================================="
echo "Generating UFineBench code-switch data"
echo "========================================="
echo "Input directory:  $INPUT_DIR"
echo "Output directory: $OUTPUT_DIR"
echo "Device:           $DEVICE"
echo "Languages:        ${LANGUAGES[*]}"
echo "Variants/caption: $NUM_VARIANTS"
echo "========================================="
echo ""

for lan in "${LANGUAGES[@]}"; do
    echo "===================================="
    echo "Generating code-switch data for: $lan"
    echo "===================================="

    if "$PYTHON_BIN" "$REPO_ROOT/tools/offline_code_switch.py" \
        --lang "$lan" \
        --input "$INPUT_DIR/train_reid_${lan}.json" \
        --output "$OUTPUT_DIR/train_reid_${lan}_cs.json" \
        --cache "$INPUT_DIR/.cs_cache_${lan}.json" \
        --progress "$INPUT_DIR/.cs_progress_${lan}.jsonl" \
        --device "$DEVICE" \
        --num-variants "$NUM_VARIANTS" \
        --seed "$SEED"; then
        echo "[OK] code-switch data generated for $lan"
    else
        echo "[FAILED] code-switch generation failed for $lan"
        exit 1
    fi
    echo ""
done

echo "========================================="
echo "Code-switch data generated for all languages."
echo "========================================="
echo ""
echo "Generated files:"
ls -lh "$OUTPUT_DIR"/train_reid_*_cs.json

echo ""
echo "Next steps:"
echo "1. Enable code-switch in your UFineBench config (see config/examples/visela_ufinebench.yaml):"
echo "   data:"
echo "     use_code_switch: true"
echo "     code_switch_dir: '$OUTPUT_DIR/'"
echo ""
echo "2. Start training:"
echo "   torchrun --nproc_per_node=4 main.py --config local_visela_ufinebench.yaml"
