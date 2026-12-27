"""Read-only NVML and Level Zero Sysman access. Never equate an error with idle."""

from __future__ import annotations

import ctypes as c
import os
import re
import time
from contextlib import contextmanager

from gpu_lab.hardware.native import HEADER, U32, U64, Pci, Ptr, call, handles, library


def memory(used, total):
    if not 0 <= used <= total or not 0 < total < 2**63:
        raise ValueError("invalid local GPU memory counters")
    return {"used_bytes": used, "total_bytes": total}


class NvMemory(c.Structure):
    _fields_ = [("total", U64), ("free", U64), ("used", U64)]


class Utilization(c.Structure):
    _fields_ = [("gpu", U32), ("memory", U32)]


class Nvidia:
    def __init__(self, lib, pci):
        self.lib = lib
        self.device = Ptr()
        call(lib, "nvmlDeviceGetHandleByPciBusId_v2", pci.encode("ascii"), c.byref(self.device))
        if not self.device.value:
            raise ValueError(f"NVML did not find {pci}")
        current, pending = U32(), U32()
        # NVML_ERROR_NOT_SUPPORTED (3) is normal on devices without MIG.
        call(lib, "nvmlDeviceGetMigMode", self.device, c.byref(current), c.byref(pending), accept=(3,))
        if current.value or pending.value:
            raise ValueError("MIG instances are outside the physical GPU guard's scope")

    def selector(self):
        uuid = c.create_string_buffer(96)
        call(self.lib, "nvmlDeviceGetUUID", self.device, uuid, len(uuid))
        raw = uuid.value.decode("ascii")
        if not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", raw):
            raise ValueError("NVML did not provide an unambiguous GPU UUID")
        return raw

    def memory(self):
        info = NvMemory()
        call(self.lib, "nvmlDeviceGetMemoryInfo", self.device, c.byref(info))
        return memory(info.used, info.total)

    def clients(self, kind):
        count = U32()
        status = call(
            self.lib,
            f"nvmlDeviceGet{kind}RunningProcesses_v3",
            self.device,
            c.byref(count),
            None,
            accept=(7,),
        )  # NVML_ERROR_INSUFFICIENT_SIZE
        return max(count.value, int(status == 7))

    def sample(self):
        display, util = U32(), Utilization()
        call(self.lib, "nvmlDeviceGetDisplayActive", self.device, c.byref(display))
        call(self.lib, "nvmlDeviceGetUtilizationRates", self.device, c.byref(util))
        if util.gpu > 100:
            raise ValueError("invalid GPU utilization counter")
        return {
            **self.memory(),
            "busy_pct": util.gpu,
            "clients": self.clients("Compute") + self.clients("Graphics"),
            "display_active": bool(display.value),
        }


class MemProperties(c.Structure):
    _fields_ = HEADER + [
        ("type", U32),
        ("onSubdevice", c.c_uint8),
        ("subdeviceId", U32),
        ("location", U32),
        ("physicalSize", U64),
        ("busWidth", c.c_int32),
        ("numChannels", c.c_int32),
    ]


class MemState(c.Structure):
    _fields_ = HEADER + [("health", U32), ("free", U64), ("size", U64)]


class ProcessState(c.Structure):
    _fields_ = HEADER + [("pid", U32), ("mem", U64), ("shared", U64), ("engines", U32)]


class EngineProperties(c.Structure):
    _fields_ = HEADER + [("type", U32), ("onSubdevice", c.c_uint8), ("subdeviceId", U32)]


class EngineStats(c.Structure):
    _fields_ = [("active", U64), ("timestamp", U64)]


class Intel:
    def __init__(self, lib, pci):
        self.lib = lib
        call(lib, "zesInit", 1)  # Standalone Sysman. Do not initialize the compute driver here.
        matches = []
        for driver in handles(lib, "zesDriverGet"):
            for device in handles(lib, "zesDeviceGet", driver):
                address = Pci(stype=2)
                call(lib, "zesDevicePciGetProperties", device, c.byref(address))
                if address.address() == pci:
                    matches.append(device)
        if len(matches) != 1:
            raise ValueError(f"Sysman could not uniquely identify {pci}")
        self.device = matches[0]
        self.modules = []
        for module in handles(lib, "zesDeviceEnumMemoryModules", self.device):
            prop = MemProperties(stype=0xB)
            call(lib, "zesMemoryGetProperties", module, c.byref(prop))
            if prop.location == 1:  # ZES_MEM_LOC_DEVICE
                self.modules.append(module)
        if not self.modules:
            raise ValueError("guarded Intel jobs require dedicated local GPU memory")

    def memory(self):
        total = used = 0
        for module in self.modules:
            state = MemState(stype=0x1E)
            call(self.lib, "zesMemoryGetState", module, c.byref(state))
            memory(state.size - state.free, state.size)
            used += state.size - state.free
            total += state.size
        return memory(used, total)

    def clients(self):
        count = U32()
        call(self.lib, "zesDeviceProcessesGetState", self.device, c.byref(count), None)
        if count.value > 4096:
            raise ValueError("too many active GPU clients")
        if not count.value:
            return 0
        states = (ProcessState * count.value)()
        for state in states:
            state.stype = 0x16
        call(self.lib, "zesDeviceProcessesGetState", self.device, c.byref(count), states)
        if count.value > len(states):
            raise ValueError("GPU client list changed during query")
        # A render node opened by this Sysman reader may be included in the list.
        return sum(s.pid != os.getpid() for s in states[: count.value])

    def activity(self, engines):
        result = []
        for engine in engines:
            stats = EngineStats()
            call(self.lib, "zesEngineGetActivity", engine, c.byref(stats))
            result.append((stats.active, stats.timestamp))
        return result

    def busy(self):
        engines = handles(self.lib, "zesDeviceEnumEngineGroups", self.device)
        aggregates = []
        for engine in engines:
            prop = EngineProperties(stype=5)
            call(self.lib, "zesEngineGetProperties", engine, c.byref(prop))
            if prop.type == 0:  # ZES_ENGINE_GROUP_ALL, possibly one per tile
                aggregates.append(engine)
        observed = aggregates or engines
        first = self.activity(observed)
        time.sleep(0.05)
        second = self.activity(observed)
        values = []
        for (busy0, t0), (busy1, t1) in zip(first, second, strict=True):
            if t1 <= t0 or busy1 < busy0:
                raise ValueError("invalid Intel engine activity counters")
            values.append(min(100.0, 100 * (busy1 - busy0) / (t1 - t0)))
        return max(values)

    def sample(self):
        return {**self.memory(), "busy_pct": self.busy(), "clients": self.clients()}


@contextmanager
def monitor(backend, pci):
    if backend == "nvidia":
        lib = library("libnvidia-ml.so.1")
        call(lib, "nvmlInit_v2")
        try:
            yield Nvidia(lib, pci)
        finally:
            call(lib, "nvmlShutdown")
    elif backend == "intel":
        yield Intel(library("libze_loader.so.1"), pci)
    else:
        raise ValueError(f"unknown telemetry backend {backend}")
