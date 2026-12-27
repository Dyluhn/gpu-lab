"""Small Linux driver bindings shared by the probe and isolated PyTorch worker.

This file can run with a different interpreter and no installed GPU Lab package.
Use the PCI address as the join key. Runtime ordinals have no meaning across
processes with different masks, even on a machine with just two identical GPUs.
"""

from __future__ import annotations

import ctypes as c
import hashlib
import json
import os
import re
import runpy
import sys
from pathlib import Path

U32 = c.c_uint32
U64 = c.c_uint64
Ptr = c.c_void_p
HEADER = [("stype", U32), ("pNext", Ptr)]


def library(name):
    try:
        return c.CDLL(name)
    except OSError as exc:
        raise ValueError(f"cannot load {name}. Check the GPU driver and library path") from exc


def call(lib, name, *args, accept=()):
    function = getattr(lib, name, None)
    if function is None:
        raise ValueError(f"driver is missing {name}")
    status = function(*args)
    if status and status not in accept:
        raise ValueError(f"{name} failed (driver status {status:#x})")
    return status


def scalar(lib, name, *args):
    value = U32()
    call(lib, name, *args, c.byref(value))
    return value.value


def handles(lib, name, *args):
    """Preserve pointer width and reject changes between the two enumeration calls."""
    count = U32()
    call(lib, name, *args, c.byref(count), None)
    if not 0 < count.value <= 4096:
        raise ValueError(f"{name} returned {count.value} entries")
    result = (Ptr * count.value)()
    call(lib, name, *args, c.byref(count), result)
    if count.value != len(result) or not all(result):
        raise ValueError(f"inconsistent handles from {name}")
    return [Ptr(p) for p in result]


class Pci(c.Structure):
    # ze_pci_ext_properties_t and zes_pci_properties_t share a common prefix.
    _fields_ = HEADER + [
        ("domain", U32),
        ("bus", U32),
        ("device", U32),
        ("function", U32),
        ("gen", c.c_int32),
        ("width", c.c_int32),
        ("bandwidth", c.c_int64),
        ("sysmanCounters", c.c_uint8 * 3),
    ]

    def address(self):
        return f"{self.domain:04x}:{self.bus:02x}:{self.device:02x}.{self.function}"


class DeviceProperties(c.Structure):
    _fields_ = HEADER + [
        ("type", U32),
        ("vendor", U32),
        ("device", U32),
        ("flags", U32),
        ("subdeviceId", U32),
        ("coreClockRate", U32),
        ("maxMemAllocSize", U64),
        ("maxHardwareContexts", U32),
        ("maxCommandQueuePriority", U32),
        ("numThreadsPerEU", U32),
        ("physicalEUSimdWidth", U32),
        ("numEUsPerSubslice", U32),
        ("numSubslicesPerSlice", U32),
        ("numSlices", U32),
        ("timerResolution", U64),
        ("timestampValidBits", U32),
        ("kernelTimestampValidBits", U32),
        ("uuid", c.c_uint8 * 16),
        ("name", c.c_char * 256),
    ]


class DriverProperties(c.Structure):
    _fields_ = HEADER + [("uuid", c.c_uint8 * 16), ("version", U32)]


def intel_devices():
    """Resolve root device ordinals using the driver's actual order in this process."""
    lib = library("libze_loader.so.1")
    call(lib, "zeInit", 1)  # ZE_INIT_FLAG_GPU_ONLY
    drivers = handles(lib, "zeDriverGet")
    if len(drivers) != 1:
        raise ValueError("need a single Level Zero GPU driver to select an unambiguous root device")
    driver = drivers[0]
    version = DriverProperties(stype=1)
    call(lib, "zeDriverGetProperties", driver, c.byref(version))
    devices = []
    for handle in handles(lib, "zeDeviceGet", driver):
        pci = Pci(stype=0x10008)
        call(lib, "zeDevicePciGetPropertiesExt", handle, c.byref(pci))
        prop = DeviceProperties(stype=3)
        call(lib, "zeDeviceGetProperties", handle, c.byref(prop))
        if prop.type != 1 or prop.vendor != 0x8086:
            raise ValueError("unexpected non-Intel GPU in the Level Zero device list")
        devices.append(
            {
                "pci": pci.address(),
                "arch": f"intel-{prop.device:04x}",
                "integrated": bool(prop.flags & 1),
                "runtime_key": device_key(prop.uuid),
                "level_zero": scalar(lib, "zeDriverGetApiVersion", driver),
                "driver": version.version,
            }
        )
    return devices


def device_key(uuid):
    if not any(uuid):
        raise ValueError("driver returned an empty device identifier")
    return hashlib.sha256(bytes(uuid)).hexdigest()


def cuda_identity():
    lib = library("libcuda.so.1")
    call(lib, "cuInit", 0)
    count = scalar(lib, "cuDeviceGetCount")
    if count != 1:
        raise ValueError(f"CUDA must expose exactly one device, got {count}")
    device = c.c_int()
    call(lib, "cuDeviceGet", c.byref(device), 0)
    address = c.create_string_buffer(64)
    call(lib, "cuDeviceGetPCIBusId", address, len(address), device)
    uuid = (c.c_uint8 * 16)()
    call(lib, "cuDeviceGetUuid_v2", c.byref(uuid), device)
    major, minor = c.c_int(), c.c_int()
    call(lib, "cuDeviceGetAttribute", c.byref(major), 75, device)  # COMPUTE_CAPABILITY_MAJOR
    call(lib, "cuDeviceGetAttribute", c.byref(minor), 76, device)  # COMPUTE_CAPABILITY_MINOR
    if major.value <= 0 or not 0 <= minor.value <= 9:
        raise ValueError("invalid CUDA compute capability")
    return {
        "pci": address.value.decode("ascii").lower(),
        "arch": f"sm_{major.value}{minor.value}",
        "runtime_key": device_key(uuid),
        "cuda": scalar(lib, "cuDriverGetVersion"),
    }


def identify(backend, expected):
    if backend == "nvidia":
        observed = cuda_identity()
        api = "cuda"
    elif backend == "intel":
        devices = intel_devices()
        if len(devices) != 1:
            raise ValueError(f"Level Zero must expose exactly one root device, got {len(devices)}")
        observed = devices[0]
        if observed["integrated"]:
            raise ValueError("guarded Intel jobs require a discrete GPU with local memory")
        api = "level_zero"
    else:
        raise ValueError(f"unsupported runtime {backend}")
    if observed["pci"] != expected or not re.fullmatch(
        r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", expected
    ):
        raise ValueError(f"{api} sees {observed['pci']}, expected {expected}")
    if observed[api] <= 0:
        raise ValueError(f"invalid {api} version")
    return dict(observed, backend=backend, visible=1, local=0)


def torch_device(torch):
    """Check the masked driver in the worker process before allocating tensors."""
    backend = os.environ["GPU_LAB_BACKEND"]
    expected = os.environ["GPU_LAB_EXPECT_PCI"]
    kind = "xpu" if backend == "intel" else "cuda"
    if backend == "amd":
        if not torch.version.hip:
            raise ValueError("the AMD device needs a ROCm build of PyTorch")
        probe = Path(__file__).resolve().parents[1] / "feedback/probe.py"
        identity = runpy.run_path(str(probe))["check"](library("libamdhip64.so"), expected)
    else:
        if backend == "nvidia" and (not torch.version.cuda or torch.version.hip):
            raise ValueError("the NVIDIA device needs a CUDA build of PyTorch")
        identity = identify(backend, expected)
        if identity["runtime_key"] != os.environ.get("GPU_LAB_RUNTIME_KEY"):
            raise ValueError("worker and probe GPU identifiers disagree")
    api = getattr(torch, kind, None)
    if not api or identity["visible"] != 1 or api.device_count() != 1:
        raise ValueError(f"need PyTorch with exactly one visible {kind} device")
    return identity, api, torch.device(kind, 0)


if __name__ == "__main__":
    try:
        if sys.argv[1] == "resolve-intel":
            print(json.dumps(intel_devices()))
        else:
            print(json.dumps(identify(sys.argv[1], os.environ["GPU_LAB_EXPECT_PCI"])))
    except (OSError, ValueError) as error:
        sys.exit(str(error))
