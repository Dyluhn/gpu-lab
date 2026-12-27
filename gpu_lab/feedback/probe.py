"""Run under gpu-guard in its own short-lived process, before any workload."""

import ctypes
import json
import os
import sys


def check(hip, expected: str) -> dict:
    addresses = expected.lower().split(",")
    if len(set(addresses)) != len(addresses) or "" in addresses:
        raise ValueError("expected distinct PCI addresses")
    count = ctypes.c_int()
    rc = hip.hipGetDeviceCount(ctypes.byref(count))
    if rc or count.value != len(addresses):
        want = "one device" if len(addresses) == 1 else f"{len(addresses)} devices"
        raise ValueError(f"HIP must expose exactly {want}, got {count.value} (status {rc})")
    observed = []
    for local, wanted in enumerate(addresses):
        pci = ctypes.create_string_buffer(64)
        rc = hip.hipDeviceGetPCIBusId(pci, len(pci), local)
        address = pci.value.decode("ascii").lower()
        if rc or address != wanted:
            raise ValueError(f"visible HIP device {local} is {address!r}, expected {wanted} (status {rc})")
        observed.append(address)
    version = ctypes.c_int()
    rc = hip.hipRuntimeGetVersion(ctypes.byref(version))
    if rc or version.value <= 0:
        raise ValueError(f"HIP version query failed (status {rc})")
    return {
        "visible": count.value,
        "local": 0 if count.value == 1 else list(range(count.value)),
        "pci": ",".join(observed),
        "hip": version.value,
    }


if __name__ == "__main__":
    try:
        print(json.dumps(check(ctypes.CDLL(sys.argv[1]), os.environ["GPU_LAB_EXPECT_PCI"])))
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
