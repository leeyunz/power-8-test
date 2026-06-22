#!/bin/bash
# Apply the megatron-core 0.10.0 gpt_layer_specs HAVE_TE fix.
# This patch fixes NameError when TransformerEngine is not installed.
#
# Usage:
#   bash patches/apply_patch.sh           # dry-run (check if patch needed)
#   bash patches/apply_patch.sh --apply   # apply the patch

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PATCH_FILE="$SCRIPT_DIR/megatron_core_0.10_gpt_layer_specs.patch"

# Locate the installed gpt_layer_specs.py
TARGET=$(python -c "import megatron.core.models.gpt.gpt_layer_specs as m; print(m.__file__)" 2>/dev/null || echo "")

if [ -z "$TARGET" ]; then
    echo "ERROR: megatron-core not installed or import failed."
    exit 1
fi

echo "Target file: $TARGET"

# Check if already patched
if grep -q "use_te and HAVE_TE" "$TARGET" 2>/dev/null; then
    echo "Patch already applied. Nothing to do."
    exit 0
fi

if [ "${1:-}" = "--apply" ]; then
    echo "Applying patch..."
    # The patch was generated from the package root, so cd there
    PKG_ROOT=$(python -c "import megatron.core; print(megatron.core.__path__[0].rsplit('/', 2)[0])")
    cd "$PKG_ROOT"
    patch -p1 < "$PATCH_FILE"
    echo "Patch applied successfully."
else
    echo ""
    echo "DRY RUN: patch not yet applied. To apply, run:"
    echo "  bash patches/apply_patch.sh --apply"
    echo ""
    echo "Preview of changes needed:"
    grep -n "use_te and moe_grouped_gemm\|use_te and fp8\|use_te=True, num\|TELayerNormColumnParallelLinear if use_te else\|TEColumnParallelLinear if use_te else" "$TARGET" || true
fi
