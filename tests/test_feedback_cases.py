"""Small synthetic RKB recordings for the offline index. No engine dependency."""

import struct

import pytest

from gpu_lab.feedback.cli import dispatch, parser
from gpu_lab.radiance.feedback_cases import Reader


def pack(fmt, *values):
    return struct.pack("<" + fmt, *values)


def string(s):
    return pack("I", len(s)) + s.encode("ascii")


def recording(version=6, name="projection", ref=True, encoded=True):
    data = b"RKB1" + pack("II", version, 1024)
    data += string("model") + string("cpu") + string("today") + pack("I", 1)
    data += string(name) + pack("Qq", 123, 8) + string("range")
    if version == 4:
        data += b"\0"
    data += pack("I", 1) + string("N") + pack("IQd", 1, 256, 0) + string("")
    data += pack("IIIIqBIBqqqB", 1, 1, 1, 1, 2, 0, 0, 0, 0, -1, 0, encoded)
    if encoded:
        data += bytes(48) + pack("II", 1, 0) + bytes(8 * 64) + pack("IIqq", 1, 0, 1, 2)
    data += bytes([ref])
    if ref:
        data += pack("qdqIff", 2, 5.0, 0, 2, 1.0, 2.0)
        if version >= 5:
            data += pack("I", 32) + bytes(256)
    return data


@pytest.mark.parametrize("version", [4, 5, 6])
def test_recorded_operations_and_oracle(version):
    d = Reader(recording(version)).cases()
    assert d["ops"] == {"projection": {"cases": 1, "m": [8], "with_reference": 1}}
    assert d["version"] == version and d["oracle"] == "cpu"
    assert Reader(recording(version, ref=False, encoded=False)).cases()["ops"]["projection"]["with_reference"] == 0


def test_never_infer_from_damaged_index():
    good = recording()
    for src in [
        b"",
        b"XXXX" + good[4:],
        recording(7),
        good[:-1],
        good + b"0",
        good[:12] + pack("I", 2**31),
        recording(name=""),
        good[:40],
    ]:
        with pytest.raises(ValueError):
            Reader(src).cases()


def test_filter_directory_without_starting_runtime(tmp_path):
    for idx, name in enumerate(["projection", "projection", "attention"]):
        (tmp_path / f"{idx}.rkb").write_bytes(recording(name=name, ref=idx != 0))
    argv = ["radiance-cases", str(tmp_path), str(tmp_path / "2.rkb"), "--op", "proj"]
    args = parser().parse_args(argv)
    result = dispatch(args, argv)
    assert result["files"] == 3 and result["operations"] == 1 and result["cases"] == 2
    best = result["top"][0]["most_recorded_references"]
    assert best["fixture"].endswith("1.rkb")
    args.op = "unrecorded"
    assert dispatch(args, argv)["verdict"] == "incomplete"
    args.full, args.op = True, None
    assert len(dispatch(args, argv)["top"]) == 2
    (tmp_path / "bad.rkb").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="bad.rkb"):
        dispatch(args, argv)


def test_selecting_cases_preserves_the_original_answer_bytes(tmp_path):
    source = tmp_path / "input.rkb"
    base = recording()
    header = base.index(string("projection"))
    other = recording(name="other")
    offset = other.index(string("other"))
    original = base[: header - 4] + pack("I", 3) + other[offset:] + base[header:] * 2
    source.write_bytes(original)
    out = tmp_path / "selection"
    argv = [
        "radiance-slice",
        "--fixture",
        str(source),
        "--out",
        str(out),
        "--op",
        "projection",
        "--where",
        "N=256",
        "--limit",
        "1",
    ]
    args = parser().parse_args(argv)
    args.dry_run = True
    plan = dispatch(args, argv)
    assert plan["matched"] == 2 and plan["selected"] == 1 and not out.exists()
    args.dry_run = False
    assert dispatch(args, argv)["verdict"] == "selected"
    assert (out / "subset.rkb").read_bytes() == base
    assert source.read_bytes() == original
    with pytest.raises(ValueError, match="new directory"):
        dispatch(args, argv)
    args.out, args.where = tmp_path / "absent", ["M=9"]
    assert dispatch(args, argv)["verdict"] == "incomplete" and not args.out.exists()


def test_cannot_select_missing_reference(tmp_path):
    source = tmp_path / "input.rkb"
    source.write_bytes(recording(ref=False))
    argv = ["radiance-slice", "--fixture", str(source), "--out", str(tmp_path / "out"), "--op", "projection"]
    with pytest.raises(ValueError, match="reference"):
        dispatch(parser().parse_args(argv), argv)
