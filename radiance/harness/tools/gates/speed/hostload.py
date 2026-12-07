#!/usr/bin/env python3
"""hostload.py -- sample the host's CPU load beside a running server, one JSON line per sample.

    hostload.py <out.jsonl> [period_s (2)] [cgroup dir of the server]

Each line: t, the load averages, the cores busy over the last period on the whole host (/proc/stat),
and -- when a cgroup is given -- the cores the server's cgroup used (cpu.stat usage_usec), the rest
("foreign": everything that is not the server, the harness's own clients included), the three
foreign processes that used the most CPU (so a disturbance can be named, not only sized), the whole
host's disk read/write MB/s (/proc/diskstats, whole disks), and how many processes OUTSIDE the
server's cgroup hold the GPU (/sys/class/kfd/kfd/proc: a squatter, or another job that started
without the lock). The load average alone cannot tell a busy server from a busy neighbour: the
server's own threads are part of it. Runs until killed, or until the server's cgroup
is gone. Linux only (procfs, cgroup v2, amdkfd). radiance-exl3 P0. Apache-2.0.
"""
import json
import os
import sys
import time

HZ = os.sysconf("SC_CLK_TCK")


def host_busy_s():
    with open("/proc/stat") as f:
        v = [int(x) for x in f.readline().split()[1:]]
    idle = v[3] + v[4]                      # idle + iowait
    return (sum(v[:8]) - idle) / HZ


def cgroup_s(cg):
    with open(os.path.join(cg, "cpu.stat")) as f:
        for line in f:
            k, val = line.split()
            if k == "usage_usec":
                return int(val) / 1e6
    raise RuntimeError(f"no usage_usec in {cg}/cpu.stat")


def proc_ticks():
    """{pid: (name, utime + stime ticks)} for every process and kernel thread."""
    out = {}
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/stat") as f:
                s = f.read()
        except OSError:
            continue
        rest = s[s.rindex(")") + 2:].split()
        out[pid] = (s[s.index("(") + 1:s.rindex(")")], int(rest[11]) + int(rest[12]))
    return out


def in_cgroup(pid, cg_rel):
    try:
        with open(f"/proc/{pid}/cgroup") as f:
            return f.read().strip() == f"0::{cg_rel}"
    except OSError:
        return False


def top_foreign(before, after, dt, cg_rel, n=3):
    """The n processes outside the server's cgroup that used the most CPU between two proc_ticks()."""
    used = sorted(((after[p][1] - before[p][1], p) for p in after if p in before), reverse=True)
    top = []
    for d, p in used:
        if d <= 0 or len(top) == n:
            break
        if not in_cgroup(p, cg_rel):
            top.append([after[p][0], round(d / HZ / dt, 2)])
    return top


def disk_mb():
    """Bytes read and written so far by whole disks (nvme*n*, sd*, vd*), in MB."""
    r = w = 0
    with open("/proc/diskstats") as f:
        for line in f:
            v = line.split()
            name = v[2]
            whole = (name.startswith("nvme") and "p" not in name[4:]) or \
                    (name[:2] in ("sd", "vd") and not name[-1].isdigit())
            if whole:
                r, w = r + int(v[5]), w + int(v[9])
    return r * 512 / 1e6, w * 512 / 1e6


def cgroup_read_mb(cg):
    """Bytes the cgroup read from block devices so far (io.stat rbytes), in MB; None without the io controller."""
    try:
        with open(os.path.join(cg, "io.stat")) as f:
            return sum(int(kv[7:]) for line in f for kv in line.split() if kv.startswith("rbytes=")) / 1e6
    except OSError:
        return None


GIB = 1 << 30
SNAP_GIB = float(os.environ.get("HOSTLOAD_SNAP_GIB", "16"))   # under this MemAvailable, the top-10 RSS is recorded


def memory(cg):
    """Host memory and who holds it, GiB: MemAvailable, swap used, zram's own RAM, GTT on every amdgpu card
    (system RAM the driver pins for a GPU: not in any process's RSS), and the server cgroup's memory.current and
    anon (P6 2026-10-11: two passes ran the host out of memory as cstep2 began)."""
    mi = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            mi[k] = int(v.split()[0]) * 1024
    out = {"mem_avail_gib": round(mi["MemAvailable"] / GIB, 2),
           "swap_used_gib": round((mi["SwapTotal"] - mi["SwapFree"]) / GIB, 2)}
    zram = 0
    for d in os.listdir("/sys/block"):
        if d.startswith("zram"):
            try:
                with open(f"/sys/block/{d}/mm_stat") as f:
                    zram += int(f.read().split()[2])          # mem_used_total
            except (OSError, IndexError, ValueError):
                pass
    out["zram_ram_gib"] = round(zram / GIB, 2)
    gtt, seen = 0, set()
    for c in os.listdir("/sys/class/drm"):            # cardN and renderDN name the same PCI device: count it once
        dev = os.path.realpath(f"/sys/class/drm/{c}/device")
        if dev in seen:
            continue
        try:
            with open(os.path.join(dev, "mem_info_gtt_used")) as f:
                gtt += int(f.read())
            seen.add(dev)
        except (OSError, ValueError):
            pass
    out["gtt_used_gib"] = round(gtt / GIB, 2)
    if cg:
        try:
            with open(os.path.join(cg, "memory.current")) as f:
                out["server_mem_gib"] = round(int(f.read()) / GIB, 2)
            with open(os.path.join(cg, "memory.stat")) as f:
                out["server_anon_gib"] = round(next(int(l.split()[1]) for l in f if l.startswith("anon ")) / GIB, 2)
        except (OSError, StopIteration, ValueError):
            pass
    return out


def top_rss(n=10):
    """The n processes holding the most RSS: [name, pid, GiB, cgroup]."""
    rows = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/statm") as f:
                rss = int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
            with open(f"/proc/{pid}/comm") as f:
                name = f.read().strip()
            with open(f"/proc/{pid}/cgroup") as f:
                cgroup = f.read().strip().split("::", 1)[-1]
        except (OSError, IndexError, ValueError):
            continue
        rows.append([name, int(pid), round(rss / GIB, 2), cgroup])
    return sorted(rows, key=lambda r: -r[2])[:n]


def _scoped_gpu_ids():
    """SPEED_CARDS (run_pass.sh, 2026-10-15): the KFD gpu_ids of the cards this pass uses, or None for every card."""
    cards = os.environ.get("SPEED_CARDS", "").strip()
    if not cards:
        return None
    ids = set()
    for bdf in cards.lower().split(","):
        try:
            bus, rest = bdf.split(":")[1], bdf.split(":")[2]
            loc = (int(bus, 16) << 8) | (int(rest.split(".")[0], 16) << 3) | int(rest.split(".")[1])
        except (IndexError, ValueError):
            continue
        base = "/sys/class/kfd/kfd/topology/nodes"
        for node in os.listdir(base):
            try:
                with open(f"{base}/{node}/properties") as f:
                    if f"location_id {loc}" in f.read().splitlines():
                        with open(f"{base}/{node}/gpu_id") as g:
                            ids.add(g.read().strip())
            except OSError:
                pass
    return ids


def kfd_foreign(cg_rel):
    """Processes holding /dev/kfd whose cgroup is not the server's (with SPEED_CARDS: only those holding VRAM on
    one of those cards -- a job on another card under that card's lock is not this pass's contamination)."""
    n = 0
    ids = _scoped_gpu_ids()
    for pid in os.listdir("/sys/class/kfd/kfd/proc"):
        if ids is not None:
            on_ours = False
            for gid in ids:
                try:
                    with open(f"/sys/class/kfd/kfd/proc/{pid}/vram_{gid}") as f:
                        on_ours = on_ours or int(f.read().strip() or 0) > 0
                except (OSError, ValueError):
                    pass
            if not on_ours:
                continue
        try:
            with open(f"/proc/{pid}/cgroup") as f:
                mine = f.read().strip() == f"0::{cg_rel}"
        except OSError:                     # gone, or not ours to read: a GPU client all the same
            mine = False
        n += not mine
    return n


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: hostload.py <out.jsonl> [period_s] [cgroup dir]")
    out = sys.argv[1]
    period = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
    cg = sys.argv[3] if len(sys.argv) > 3 else None
    t0, b0, d0 = time.time(), host_busy_s(), disk_mb()
    s0 = cgroup_s(cg) if cg else None
    r0 = cgroup_read_mb(cg) if cg else None
    p0 = proc_ticks() if cg else None
    with open(out, "a") as f:
        while True:
            time.sleep(period)
            t1, b1, d1 = time.time(), host_busy_s(), disk_mb()
            with open("/proc/loadavg") as la:
                load = [float(x) for x in la.read().split()[:3]]
            row = {"t": round(t1, 3), "load1": load[0], "load5": load[1], "load15": load[2],
                   "busy_cores": round((b1 - b0) / (t1 - t0), 3),
                   "disk_read_mb_s": round((d1[0] - d0[0]) / (t1 - t0), 1),
                   "disk_write_mb_s": round((d1[1] - d0[1]) / (t1 - t0), 1)}
            row.update(memory(cg))
            if row["mem_avail_gib"] < SNAP_GIB:
                row["top_rss"] = top_rss()
            if cg:
                try:
                    s1 = cgroup_s(cg)
                except OSError:              # the server's cgroup is gone: it stopped
                    break
                row["server_cores"] = round((s1 - s0) / (t1 - t0), 3)
                row["foreign_cores"] = round(row["busy_cores"] - row["server_cores"], 3)
                row["kfd_foreign"] = kfd_foreign(cg[len("/sys/fs/cgroup"):])
                r1 = cgroup_read_mb(cg)   # the server's own disk reads: page-ins of its container, its disk tier
                if r0 is not None and r1 is not None:
                    row["server_read_mb_s"] = round((r1 - r0) / (t1 - t0), 1)
                r0 = r1
                p1 = proc_ticks()
                row["top_foreign"] = top_foreign(p0, p1, t1 - t0, cg[len("/sys/fs/cgroup"):])
                s0, p0 = s1, p1
            f.write(json.dumps(row) + "\n")
            f.flush()
            t0, b0, d0 = t1, b1, d1


if __name__ == "__main__":
    main()
