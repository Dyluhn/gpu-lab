"""The contract file: the shipped contracts load; an unknown key, a wrong type, a missing key or another schema
version is refused by its path; a section left out becomes untested cells and an incomplete verdict."""
from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from gpu_lab.contract.engine import runner, spec
from gpu_lab.contract.engine.verdict import verdict

ROOT = Path(__file__).resolve().parent.parent
FULL = ROOT / "contract" / "contracts" / "full.yaml"
FAST = ROOT / "contract" / "contracts" / "fast.yaml"
RAW = yaml.safe_load(FULL.read_text(encoding="utf-8"))


def with_change(change) -> dict:
    raw = copy.deepcopy(RAW)
    change(raw)
    return raw


def test_the_soak_tier_holds_only_soak():
    soak = spec.load(ROOT / "contract" / "contracts" / "soak.yaml")
    assert (soak.name, soak.tier, soak.kernel) == ("soak", "soak", None)
    assert [name for name in spec.CHECKS if getattr(soak.engine, name) is not None] == ["soak"]
    assert soak.engine.soak.duration_s == 1800 and soak.engine.soak.prompt_tokens == (64, 1000, 8000)
    full, fast = spec.load(FULL), spec.load(FAST)
    assert full.engine.soak is None and full.not_in_tier == ()   # untested in full alone: a release merges a soak run
    assert fast.engine.soak is None and fast.not_in_tier == ("soak",)   # not asked for in the fast tier
    with pytest.raises(spec.SpecError, match=r"^engine\.soak\.prompt_tokens\[0\]: expected an integer >= 16"):
        spec.parse(with_change(lambda r: r["engine"].update(soak={**yaml.safe_load(
            (ROOT / "contract" / "contracts" / "soak.yaml").read_text())["engine"]["soak"], "prompt_tokens": [8]})))


def test_shipped_contracts_load():
    full, fast = spec.load(FULL), spec.load(FAST)
    assert (full.name, full.tier, fast.name, fast.tier) == ("full", "full", "fast", "fast")
    assert full.engine.decode.concurrency[-1] == "max" and full.engine.context.lengths[-1] == "max"
    assert full.engine.prefill.beside_decode == spec.BesideDecode(4, 24000, 1.5)
    assert full.engine.spec == spec.Spec((1, 2, 3, 4, 8, 16, 32), 0.6, 0.1, 0.03)
    assert full.kernel.spec_concurrency == full.engine.spec.concurrency
    assert fast.engine.spec is None and fast.engine.prefill.beside_decode is None
    assert full.engine.features == spec.FEATURES
    assert len(full.sha256) == 64 and full.sha256 != fast.sha256


def test_refuse_unknown_key_by_name():
    raw = with_change(lambda r: r["engine"]["decode"].update(cliff_pointz=0.1))
    with pytest.raises(spec.SpecError, match=r"^engine\.decode\.cliff_pointz: unknown key"):
        spec.parse(raw)


def test_refuse_unknown_section_and_top_level_key():
    with pytest.raises(spec.SpecError, match=r"^engine\.decoed: unknown key"):
        spec.parse(with_change(lambda r: r["engine"].update(decoed={})))
    with pytest.raises(spec.SpecError, match=r"^tierr: unknown key"):
        spec.parse(with_change(lambda r: r.update(tierr="fast")))


def test_refuse_wrong_type_by_name():
    with pytest.raises(spec.SpecError, match=r"^engine\.decode\.tokens: expected an integer >= 1, got '256'"):
        spec.parse(with_change(lambda r: r["engine"]["decode"].update(tokens="256")))
    with pytest.raises(spec.SpecError, match=r"^engine\.context\.model_edges: expected true or false"):
        spec.parse(with_change(lambda r: r["engine"]["context"].update(model_edges="yes")))
    with pytest.raises(spec.SpecError, match=r"^engine\.prefill\.lengths\[0\]: 'max' is not allowed"):
        spec.parse(with_change(lambda r: r["engine"]["prefill"].update(lengths=["max"])))
    with pytest.raises(spec.SpecError, match=r"^engine\.decode\.concurrency\[1\]: expected an integer"):
        spec.parse(with_change(lambda r: r["engine"]["decode"].update(concurrency=[1, "MAX"])))


def test_refuse_unknown_feature_and_nested_key():
    with pytest.raises(spec.SpecError, match=r"^engine\.features\[1\]: unknown feature 'jsonschema'"):
        spec.parse(with_change(lambda r: r["engine"].update(features=["chat", "jsonschema"])))
    with pytest.raises(spec.SpecError, match=r"^engine\.prefill\.beside_decode\.decoderz: unknown key"):
        spec.parse(with_change(lambda r: r["engine"]["prefill"]["beside_decode"].update(decoderz=4)))


def test_invariance_batch_is_a_list_and_one_int_still_reads():
    assert spec.load(FULL).engine.invariance.batch[-1] == "max" and spec.load(FAST).engine.invariance.batch == (4, 8)
    assert (spec.load(FULL).engine.invariance.prompt_tokens, spec.load(FAST).engine.invariance.prompt_tokens) == (
        (64, 4000), (64, 2000))
    assert spec.load(ROOT / "tests" / "fixtures" / "contract" / "test.yaml").engine.invariance.prompt_tokens is None
    assert spec.parse(with_change(lambda r: r["engine"]["invariance"].update(batch=8))).engine.invariance.batch == (8,)
    with pytest.raises(spec.SpecError, match=r"^engine\.invariance\.batch\[0\]: a batch of 1 is the solo run"):
        spec.parse(with_change(lambda r: r["engine"]["invariance"].update(batch=[1, 8])))
    with pytest.raises(spec.SpecError, match=r"^engine\.invariance\.batch: expected a non-empty list"):
        spec.parse(with_change(lambda r: r["engine"]["invariance"].update(batch="8")))


def test_refuse_missing_key_in_a_present_section():
    with pytest.raises(spec.SpecError, match=r"^engine\.decode\.graph: missing"):
        spec.parse(with_change(lambda r: r["engine"]["decode"].pop("graph")))
    with pytest.raises(spec.SpecError, match=r"^engine\.decode\.graph\.min_fractoin: unknown key"):
        spec.parse(with_change(lambda r: r["engine"]["decode"]["graph"].update(min_fractoin=1.0)))
    with pytest.raises(spec.SpecError, match=r"^engine\.cache\.evict_prefixes: missing"):
        spec.parse(with_change(lambda r: r["engine"]["cache"].pop("evict_prefixes")))
    with pytest.raises(spec.SpecError, match=r"^engine: missing"):
        spec.parse(with_change(lambda r: r.pop("engine")))
    assert spec.parse(with_change(lambda r: r.pop("kernel"))).kernel is None   # an engine-only tier


@pytest.mark.parametrize("version", [2, 0, "1", True, None])
def test_refuse_other_schema_versions(version):
    with pytest.raises(spec.SpecError, match=r"^contract: schema version .* is not supported"):
        spec.parse(with_change(lambda r: r.update(contract=version)))


def test_load_refuses_a_file_that_is_not_yaml(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("contract: [1\n", encoding="utf-8")
    with pytest.raises(spec.SpecError, match="not YAML"):
        spec.load(bad)
    with pytest.raises(spec.SpecError, match="cannot read"):
        spec.load(tmp_path / "absent.yaml")


class Quiet:
    def log(self, line: str) -> None:
        pass


def test_missing_sections_are_untested_and_the_verdict_incomplete():
    contract = spec.parse(with_change(lambda r: r.update(engine={})))
    cells = runner.run_checks(Quiet(), contract)
    assert {c.check for c in cells} == set(spec.CHECKS) - set(spec.OPTIONAL_CHECKS)
    assert {c.status for c in cells} == {"untested"}
    assert all("absent from the contract" in c.reason for c in cells)
    assert verdict(cells) == "incomplete"


def test_a_check_listed_not_in_this_tier_is_not_asked_for_and_any_other_left_out_is_untested():
    contract = spec.parse(with_change(lambda r: r.update(engine={"cancel": r["engine"]["cancel"]},
                                                         not_in_tier=["soak"])))
    assert contract.not_in_tier == ("soak",)
    cells = runner.run_checks(Quiet(), contract, only=["features"])   # runs nothing: features is absent
    assert {c.check for c in cells} == set(spec.CHECKS) - {"spec", "soak"}
    assert {c.status for c in cells} == {"untested"}
    with pytest.raises(spec.SpecError, match=r"^not_in_tier\[1\]: unknown check 'soakk'"):
        spec.parse(with_change(lambda r: r.update(not_in_tier=["spec", "soakk"])))
    with pytest.raises(spec.SpecError, match=r"^not_in_tier: decode has a section in engine"):
        spec.parse(with_change(lambda r: r.update(not_in_tier=["decode"])))
    with pytest.raises(spec.SpecError, match=r"^not_in_tier: expected a non-empty list"):
        spec.parse(with_change(lambda r: r.update(not_in_tier="soak")))


def test_only_leaves_the_rest_untested():
    contract = spec.parse(with_change(lambda r: r.update(engine={"cancel": r["engine"]["cancel"]})))
    cells = runner.run_checks(Quiet(), contract, only=["features"])
    cancel = next(c for c in cells if c.check == "cancel")
    assert (cancel.status, cancel.reason) == ("untested", "not selected (--only)")
