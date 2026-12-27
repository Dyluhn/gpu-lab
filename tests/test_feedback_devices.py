"""Device, process and provenance controls. These use temporary sysfs and fake HIP data."""

import fcntl
import json
import os
import subprocess
import sys

import pytest

from gpu_lab.feedback.devices import discover, group_environment, select, select_group
from gpu_lab.feedback.probe import check
from gpu_lab.feedback.session import (
    Session,
    execute,
    reserve,
    save,
    verify_machine,
    verify_scope,
)


def write(p, s):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(str(s) + "\n")


def topology(root):
    nodes = root / "class/kfd/kfd/topology/nodes"
    write(nodes / "0/properties", "gfx_target_version 0")
    for ordinal in range(2):
        node = nodes / str(ordinal + 1)
        # Intentionally mismatch DRM suffixes and KFD numbers.
        drm = root / "bus/pci/devices" / f"0000:0{ordinal + 1}:00.0" / "drm"
        (drm / f"card{3 - ordinal}").mkdir(parents=True)
        (drm / f"renderD{130 + ordinal}").mkdir()
        write(drm.parent / "mem_info_vram_used", 1024)
        write(drm.parent / "mem_info_vram_total", 8192 * 2**20)
        write(drm.parent / "gpu_busy_percent", 0)
        write(drm.parent / "power/runtime_status", "active")
        write(
            node / "properties",
            f"gfx_target_version 120001\ndomain 0\nunique_id {8 + ordinal}\n"
            f"location_id {(ordinal + 1) * 256}\ndrm_render_minor {130 + ordinal}",
        )
        write(node / "gpu_id", 100 + ordinal)
    return discover(root)


def test_topology_and_admission(tmp_path):
    cards = topology(tmp_path)
    gpu = select(cards, "1", "0000:02:00.0")
    assert gpu == select(cards, "0000:02:00.0")
    assert gpu.arch == "gfx1201" and gpu.render == "renderD131" and gpu.card == "card2"
    assert gpu.selector not in json.dumps(gpu.public())
    for invalid in ("2", "card2", "02:00.0", "-1"):
        with pytest.raises(ValueError, match="no unique"):
            select(cards, invalid)
    with pytest.raises(ValueError, match="expected"):
        select(cards, "1", cards[0].pci)
    write(tmp_path / "class/drm/card2-HDMI-A-1/status", "connected")
    with pytest.raises(ValueError, match="displays"):
        select(cards, "1")
    write(gpu.path / "unique_id", "1234")
    with pytest.raises(ValueError, match="disagree"):
        discover(tmp_path)


def test_topology_rejects_inconsistent_render_and_duplicate_selector(tmp_path):
    cards = topology(tmp_path)
    node = tmp_path / "class/kfd/kfd/topology/nodes/2/properties"
    write(node, node.read_text().replace("unique_id 9", "unique_id 8"))
    with pytest.raises(ValueError, match="ambiguous"):
        select(discover(tmp_path), "1")
    (cards[1].path / "drm/renderD131").rmdir()
    with pytest.raises(ValueError, match="inconsistent"):
        discover(tmp_path)


@pytest.mark.parametrize("mask", ["HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"])
def test_no_widening_or_composing_masks(tmp_path, mask):
    gpu = topology(tmp_path)[1]
    for parent in ({mask: "1"}, {"ROCR_VISIBLE_DEVICES": ""}, {"ROCR_VISIBLE_DEVICES": "0"}):
        with pytest.raises(ValueError):
            gpu.environment(parent)
    for allowed in ("0,1", "1", gpu.selector):
        env = gpu.environment({"ROCR_VISIBLE_DEVICES": allowed})
        assert env["ROCR_VISIBLE_DEVICES"] == gpu.selector and env["GPU_LAB_EXPECT_PCI"] == gpu.pci


def test_exclusive_advisory_lock(tmp_path, monkeypatch):
    gpu = topology(tmp_path)[1]
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    old = tmp_path / "old.lock"
    old.write_text("preserve me")
    with old.open("r") as fp:
        fcntl.flock(fp.fileno(), fcntl.LOCK_EX)
        with pytest.raises(ValueError, match="reserved"), reserve(gpu, [old]):
            pytest.fail()
    with reserve(gpu, [old]), pytest.raises(ValueError, match="reserved"), reserve(gpu):
        pytest.fail()
    assert old.read_text() == "preserve me"


def test_busy_vram_clients_and_unavailable_counters(tmp_path):
    gpu = topology(tmp_path)[1]
    assert gpu.ready(1)["busy_pct"] == 0
    client = tmp_path / "class/kfd/kfd/proc/999/vram_101"
    write(client, 1)
    with pytest.raises(ValueError, match="in use"):
        gpu.ready(1)
    client.unlink()
    with pytest.raises(ValueError, match="in use"):
        gpu.ready(0)
    write(gpu.path / "gpu_busy_percent", 50)
    with pytest.raises(ValueError, match="in use"):
        gpu.ready(1)
    (gpu.path / "gpu_busy_percent").unlink()
    with pytest.raises(ValueError, match="missing"):
        gpu.ready(1)
    write(gpu.path / "power/runtime_status", "suspended")
    assert gpu.ready(1)["power_state"] == "suspended"


class MockHip:
    count = 1
    pci = b"0000:01:00.0"

    def hipGetDeviceCount(self, count):
        count._obj.value = self.count
        return 0

    def hipDeviceGetPCIBusId(self, buf, size, ordinal):
        assert ordinal == 0
        buf.value = self.pci
        return 0

    def hipRuntimeGetVersion(self, ptr):
        ptr._obj.value = 12
        return 0


def test_probe_checks_visible_count_and_address():
    hip = MockHip()
    assert check(hip, hip.pci.decode())["hip"] == 12
    with pytest.raises(ValueError, match="expected"):
        check(hip, "0000:02:00.0")
    hip.count = 2
    with pytest.raises(ValueError, match="exactly one"):
        check(hip, hip.pci.decode())


def test_session_needs_probe_and_live_identity(tmp_path, monkeypatch):
    for key in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        monkeypatch.delenv(key, raising=False)
    card = topology(tmp_path)[1]
    session = Session(card, tmp_path, 1, 10)
    with pytest.raises(ValueError, match="confirmed"):
        session.run("job", ["false"])
    session.identity = {"pci": card.pci}
    write(tmp_path / "class/kfd/kfd/topology/nodes/2/gpu_id", 908)
    with pytest.raises(ValueError, match="changed"):
        session.run("job", ["false"])
    assert not session.history


def calibration(*addresses):
    from itertools import combinations

    from gpu_lab.calibrate.run import select_calibration

    value = {"value": 100, "method": "test", "commit": "fixture", "measured_at": "today"}
    card = {name: value for name in ("stream_gbps", "host_to_device_gbps", "dispatch_us", "graph_dispatch_us")}
    card["matrix_tflops"] = {"bf16": value}
    cards = {pci: card for pci in addresses}
    pairs = {",".join(p): {"link_gbps": value} for p in combinations(addresses, 2)}
    return {
        "calibration_cards": {"cards": cards, "pairs": pairs},
        "calibration": select_calibration(cards, pairs, addresses[0]),
        "kernel_card": addresses[0],
    }


def test_machine_must_match_device_kernel_and_physical_topology(tmp_path):
    machine = tmp_path / "machine.json"
    pci = "0000:01:00.0"
    link = {"pci": pci, "max_width": "8", "max_speed": "32", "speed": "16", "width": "8"}
    identity = {"pci": pci, "device_key": "dev", "arch": "arch", "kernel": "kernel", "hip": 123, "links": [link]}
    save(machine, {**calibration(pci), "feedback_identity": identity})
    assert verify_machine(machine, identity)["path"] == str(machine.resolve())
    for key in ("pci", "device_key", "arch", "kernel", "hip"):
        with pytest.raises(ValueError, match="calibration"):
            verify_machine(machine, {**identity, key: "moved"})
    for key in ("speed", "width", "max_width", "max_speed"):
        with pytest.raises(ValueError, match="topology"):
            verify_machine(machine, {**identity, "links": [{**link, key: "changed"}]})
    save(machine, {"kernel_card": pci})
    with pytest.raises(ValueError, match="stale"):
        verify_machine(machine, identity)


@pytest.mark.slow
def test_timeout_only_terminates_own_process_group(tmp_path):
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        with pytest.raises(ValueError, match="timed out"):
            execute([sys.executable, "-c", "import time; time.sleep(30)"], os.environ, tmp_path, 0.2)
        assert other.poll() is None
    finally:
        other.terminate()
        other.wait(timeout=3)


def test_explicit_rank_order_and_masks(tmp_path):
    cards = topology(tmp_path)
    a, b = cards
    group = select_group(cards, f"1,{a.pci}", f"{b.pci},{a.pci}")
    assert group == (b, a)
    assert group_environment(group, {"ROCR_VISIBLE_DEVICES": "0,1"}) == {
        "ROCR_VISIBLE_DEVICES": f"{b.selector},{a.selector}",
        "GPU_LAB_EXPECT_PCI": f"{b.pci},{a.pci}",
    }
    with pytest.raises(ValueError, match="outside"):
        group_environment(group, {"ROCR_VISIBLE_DEVICES": "1"})
    with pytest.raises(ValueError, match="only once"):
        select_group(cards, f"1,{b.pci}")
    with pytest.raises(ValueError, match="expected"):
        select_group(cards, "1,0", f"{a.pci},{b.pci}")
    with pytest.raises(ValueError, match="per requested"):
        select_group(cards, "1,0", b.pci)


def test_group_locks_roll_back_on_conflict(tmp_path, monkeypatch):
    a, b = topology(tmp_path)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    with reserve(b):
        with pytest.raises(ValueError, match="reserved"), reserve(a, additional=(b,)):
            pytest.fail("entered despite conflict")
        with reserve(a):
            pass


def test_group_probe_proves_rank_order(tmp_path):
    a, b = topology(tmp_path)

    class Multi(MockHip):
        count = 2

        def hipDeviceGetPCIBusId(self, buf, size, ordinal):
            buf.value = [b.pci.encode(), a.pci.encode()][ordinal]
            return 0

    assert check(Multi(), f"{b.pci},{a.pci}")["local"] == [0, 1]
    with pytest.raises(ValueError, match="expected"):
        check(Multi(), f"{a.pci},{b.pci}")


def test_calibration_needs_exact_device_and_peer_set(tmp_path):
    a, b = topology(tmp_path)
    addresses = [b.pci, a.pci]
    data = calibration(*addresses)
    verify_scope(data, addresses)
    with pytest.raises(ValueError, match="scope"):
        verify_scope(data, list(reversed(addresses)))
    data["calibration_cards"]["pairs"].clear()
    with pytest.raises(ValueError, match="scope"):
        verify_scope(data, addresses)
    data = calibration(*addresses)
    data["calibration"].pop("link_gbps")
    with pytest.raises(ValueError, match="aggregate"):
        verify_scope(data, addresses)
    data = calibration(*addresses)
    data["calibration_cards"]["pairs"][",".join(addresses)]["link_gbps"] = {"value": 1}
    with pytest.raises(ValueError, match="provenance"):
        verify_scope(data, addresses)
