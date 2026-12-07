#!/bin/sh
# Run after git submodule update --init.
set -eu
ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
apply_patch() {
    checkout="$ROOT/third_party/$1"
    patch="$ROOT/patches/$2"
    if git -C "$checkout" apply --reverse --check "$patch" 2>/dev/null; then
        echo "Skipping $2: already applied"
    elif git -C "$checkout" apply --check "$patch"; then
        git -C "$checkout" apply "$patch"
        echo "Applied $2"
    else
        echo "Failed to apply $2 in $checkout" >&2
        exit 1
    fi
}
apply_patch Magpie magpie-metrix-default-weights.patch
apply_patch exllamav3 exllamav3-1.6.7-gfx1201-sad-decode.patch
apply_patch exllamav3 exllamav3-1.6.7-rocm-include.patch
