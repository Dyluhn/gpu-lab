#!/bin/sh
# Existing trace_step.sh commands share the same implementation as the installed CLI.
exec "$(dirname "$(readlink -f "$0")")/../bin/gpu-lab" trace "$@"
