#!/bin/sh
# in_container.sh CMD... -- run CMD inside radiance/session.sh's session container (the cards it holds are devices 0..n-1).
exec docker exec -w /work "${GPU_LAB_CONTAINER:?run me as the host command of radiance/session.sh}" "$@"
