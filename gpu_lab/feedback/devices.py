"""Read-only discovery. A GPU number is a KFD ordinal, never a DRM card suffix."""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass
from pathlib import Path

from gpu_lab.calibrate.run import gfx_name


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


@dataclass(frozen=True)
class Device:
    pci: str
    ordinal: int
    arch: str
    card: str
    render: str
    selector: str
    gpu_id: int
    root: Path

    @property
    def path(self):
        return self.root / "bus/pci/devices" / self.pci

    def connectors(self):
        statuses = (self.root / "class/drm").glob(f"{self.card}-*/status")
        return sorted(p.parent.name for p in statuses if _read(p) == "connected")

    def fingerprint(self):
        # Avoid placing the hardware UUID in saved records.
        identity = [self.selector, self.arch, self.pci]
        identity.extend(_read(self.path / f) for f in ("vendor", "device", "subsystem_vendor", "subsystem_device"))
        return hashlib.sha256("|".join(identity).encode()).hexdigest()

    def links(self):
        p = self.path.resolve()
        return [
            {
                "pci": d.name,
                "speed": _read(d / "current_link_speed"),
                "width": _read(d / "current_link_width"),
                "max_speed": _read(d / "max_link_speed"),
                "max_width": _read(d / "max_link_width"),
            }
            for d in (p, *p.parents)
            if (d / "current_link_width").is_file()
        ]

    def sample(self):
        def number(field):
            raw = _read(self.path / field)
            return int(raw) if raw.isdecimal() else None

        used = number("mem_info_vram_used")
        total = number("mem_info_vram_total")
        return {
            "busy_pct": number("gpu_busy_percent"),
            "used_bytes": used,
            "total_bytes": total,
            "power_state": _read(self.path / "power/runtime_status"),
        }

    def public(self):
        return {
            "pci": self.pci,
            "ordinal": self.ordinal,
            "arch": self.arch,
            "card": self.card,
            "render": self.render,
            "device_key": self.fingerprint(),
            "connectors": self.connectors(),
            "links": self.links(),
            **self.sample(),
        }

    def environment(self, parent: dict) -> dict:
        # Never widen an existing allow-list. Reject ambiguous compositions of visibility masks.
        mask = parent.get("ROCR_VISIBLE_DEVICES")
        if mask is not None and not {self.selector, str(self.ordinal)}.intersection(mask.split(",")):
            raise ValueError(f"{self.pci} is outside the inherited ROCR_VISIBLE_DEVICES selection")
        others = [k for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL") if k in parent]
        if others:
            raise ValueError(f"ambiguous device masks ({', '.join(others)}). Use just ROCR_VISIBLE_DEVICES")
        return dict(parent, ROCR_VISIBLE_DEVICES=self.selector, GPU_LAB_EXPECT_PCI=self.pci)

    def busy_clients(self):
        procs = self.root / "class/kfd/kfd/proc"
        return [p.parent.name for p in procs.glob(f"*/vram_{self.gpu_id}") if _read(p) not in {"", "0"}]

    def ready(self, idle_mib: int, wait_s: float = 0):
        """A residual allocation after a process exit can take a moment to settle."""
        deadline = time.monotonic() + wait_s
        while True:
            sample = self.sample()
            # Runtime-suspended cards can return EBUSY for gpu_busy_percent. Do not wake
            # other GPUs just to read this counter, or treat unknown active load as idle.
            busy = sample["busy_pct"]
            if busy is None and sample["power_state"] == "suspended":
                busy = 0
            if busy is None or sample["used_bytes"] is None or not sample["total_bytes"]:
                raise ValueError(f"{self.pci}: missing VRAM or busy counters")
            if not self.busy_clients() and sample["used_bytes"] <= idle_mib * 2**20 and busy <= 5:
                return sample
            if time.monotonic() >= deadline:
                raise ValueError(
                    f"{self.pci} in use (KFD allocation, {sample['busy_pct']}% busy or "
                    f"{sample['used_bytes'] / 2**20:.1f} MiB allocated). Leave existing work running"
                )
            time.sleep(0.15)


def discover(root: Path = Path("/sys")) -> list[Device]:
    nodes = root / "class/kfd/kfd/topology/nodes"
    if not nodes.is_dir():
        raise ValueError("no KFD topology found")
    devices = []
    for node in sorted((p for p in nodes.iterdir() if p.name.isdigit()), key=lambda p: int(p.name)):
        props = dict(l.split() for l in (node / "properties").read_text().splitlines() if len(l.split()) == 2)
        version = int(props["gfx_target_version"])
        if version == 0:
            continue
        value = int(props["location_id"])
        pci = f"{int(props['domain']):04x}:{value >> 8:02x}:{(value >> 3) & 31:02x}.{value & 7}"
        path = root / "bus/pci/devices" / pci
        cards = [p.name for p in (path / "drm").glob("card*") if re.fullmatch(r"card\d+", p.name)]
        render = "renderD" + str(int(props["drm_render_minor"]))
        if len(cards) != 1 or not (path / "drm" / render).is_dir():
            raise ValueError(f"{pci}: inconsistent KFD and DRM topology, refusing to guess the device order")
        uid = int(props.get("unique_id", "0"))
        raw_id = _read(path / "unique_id")
        if raw_id:
            reported = int(raw_id, 16)
            if uid and reported and reported != uid:
                raise ValueError(f"{pci}: PCI and KFD identifiers disagree")
            uid = reported or uid
        selector = f"GPU-{uid:016x}" if uid else str(len(devices))
        devices.append(
            Device(
                pci,
                len(devices),
                gfx_name(version),
                cards[0],
                render,
                selector,
                int((node / "gpu_id").read_text()),
                root,
            )
        )
    return devices


def select(devices: list[Device], requested: str, expected: str | None = None) -> Device:
    candidates = [dev for dev in devices if requested.lower() in {str(dev.ordinal), dev.pci}]
    if len(candidates) != 1:
        raise ValueError(f"no unique GPU for {requested!r}. Run gpu-lab feedback devices")
    card = candidates[0]
    if expected is not None and card.pci != expected.lower():
        raise ValueError(f"device {requested} is {card.pci}, expected {expected}. Check the current topology")
    if len([d for d in devices if d.selector == card.selector]) != 1:
        raise ValueError("ambiguous GPU identifier")
    if card.connectors():
        raise ValueError(f"{card.pci} has connected displays. Select a non-display GPU")
    if not card.arch.startswith(("gfx11", "gfx12")):
        raise ValueError(f"{card.pci}: unsupported target {card.arch}")
    return card


def select_group(devices: list[Device], requested: str, expected: str | None = None) -> tuple[Device, ...]:
    """Keep the user's rank order. A second card always requires a second explicit selection."""
    names = requested.split(",")
    pins = expected.split(",") if expected is not None else [None] * len(names)
    if len(pins) != len(names):
        raise ValueError("need one --expect-pci entry per requested device in the same order")
    group = tuple(select(devices, name, pin) for name, pin in zip(names, pins, strict=True))
    if len({d.pci for d in group}) != len(group):
        raise ValueError("each PCI address must occur only once in the selection")
    return group


def group_environment(devices, parent: dict) -> dict:
    if not devices:
        raise ValueError("need an explicit device selection")
    # Check every rank against the original parent mask before constructing the group.
    for device in devices:
        device.environment(parent)
    return dict(
        parent,
        ROCR_VISIBLE_DEVICES=",".join(d.selector for d in devices),
        GPU_LAB_EXPECT_PCI=",".join(d.pci for d in devices),
    )
