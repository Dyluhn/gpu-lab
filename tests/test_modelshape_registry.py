"""modelshape's extension points: register_family(), --family-module, and best-effort parsing.

Every test that registers a family runs against a copy of the registry, restored afterwards.
"""
import json
import textwrap
from pathlib import Path

import pytest

from gpu_lab.modelshape import (GQA, ConfigKeys, DenseMLP, Layer, ShapeError, ShapeWarning, load_family_module, make_shape,
                        parse_config, register_family, total_params)
from gpu_lab.modelshape import families
from gpu_lab.sol.cli import main

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = ROOT / "tests" / "fixtures" / "configs"
MACHINE = ROOT / "tests" / "fixtures" / "machine" / "machine.json"
LLAMA_8B = 8_030_261_248  # meta-llama/Llama-3.1-8B, see test_modelshape.py

# A family module as a user would write it: a renamed llama with one extra key known not to change the shape.
FAMILY_MODULE = textwrap.dedent('''
    from gpu_lab.modelshape import GQA, DenseMLP, Layer, make_shape, register_family


    def parse_toy(c):
        c.false("attention_bias")
        attention = GQA(c.integer("num_attention_heads"), c.integer("num_key_value_heads"), c.integer("head_dim"),
                        window=None, output_gate=False, qk_norm=False)
        layer = Layer(attention, DenseMLP(c.integer("intermediate_size")), n_norms=2)
        return make_shape(c, [layer] * c.integer("num_hidden_layers"))


    register_family("toy_dense", parse_toy, known_keys={"toy_tokenizer_flavour"})
''')


@pytest.fixture(autouse=True)
def registry(monkeypatch):
    monkeypatch.setattr(families, "FAMILIES", dict(families.FAMILIES))
    monkeypatch.setattr(families, "WRAPPERS", dict(families.WRAPPERS))


def llama() -> dict:
    return json.loads((CONFIGS / "llama-3.1-8b.json").read_text(encoding="utf-8"))


def toy_config(tmp_path: Path) -> Path:
    c = llama()
    c.update(model_type="toy_dense", architectures=["ToyForCausalLM"], head_dim=128, toy_tokenizer_flavour="b")
    for key in ("mlp_bias", "pretraining_tp"):
        del c[key]
    path = tmp_path / "config.json"
    path.write_text(json.dumps(c), encoding="utf-8")
    return path


def run(capsys, *args: str) -> tuple[int, str, str]:
    code = main(["--machine", str(MACHINE), "--phase", "decode", "--batch", "1", "--context", "4096",
                 "--compute-dtype", "fp16", *args])
    out, err = capsys.readouterr()
    return code, out, err


# --- register_family ---

def test_registered_family_parses_like_a_built_in_one():
    def parse(c: ConfigKeys):
        c.false("attention_bias")
        c.false("mlp_bias")
        attention = GQA(c.integer("num_attention_heads"), c.integer("num_key_value_heads"), 128, None, False, False)
        return make_shape(c, [Layer(attention, DenseMLP(c.integer("intermediate_size")), n_norms=2)]
                          * c.integer("num_hidden_layers"))

    register_family("my_llama", parse, known_keys={"pretraining_tp"})
    c = llama()
    c["model_type"] = "my_llama"
    assert total_params(parse_config(c)) == LLAMA_8B


def test_registered_family_still_refuses_unread_keys():
    register_family("my_llama", families.FAMILIES["llama"][0])  # pretraining_tp not declared known this time
    c = llama()
    c["model_type"] = "my_llama"
    with pytest.raises(ShapeError, match=r"'pretraining_tp' \(model_type my_llama\)"):
        parse_config(c)


def test_registered_family_defaults_are_recorded_as_assumed():
    register_family("my_llama", families.FAMILIES["llama"][0], {"pretraining_tp"}, {"mlp_bias": False})
    c = llama()
    c["model_type"] = "my_llama"
    del c["mlp_bias"]
    assert "mlp_bias=False (absent from config.json; the my_llama config class default)" in parse_config(c).assumed


def test_duplicate_registration_is_refused():
    with pytest.raises(ValueError, match="'llama' is already registered; pass replace=True"):
        register_family("llama", families.FAMILIES["llama"][0])


def test_registration_over_a_wrapper_name_is_refused():
    with pytest.raises(ValueError, match="'gemma3' is already registered"):
        register_family("gemma3", families.FAMILIES["llama"][0])
    with pytest.raises(ValueError, match="'gemma3' is already registered"):
        register_family("my_text", families.FAMILIES["llama"][0], text_wrapper="gemma3")


def test_replace_true_overrides_a_registered_family():
    def refuse(c):
        raise ShapeError("replaced")

    register_family("llama", refuse, replace=True)
    with pytest.raises(ShapeError, match="replaced"):
        parse_config(llama())


def test_text_wrapper_registers_the_multimodal_model_type():
    register_family("my_text", families.FAMILIES["llama"][0], {"pretraining_tp"}, text_wrapper="my_vl",
                    wrapper_keys={"image_token_id"})
    text = llama()
    text["model_type"] = "my_text"
    wrapper = {"model_type": "my_vl", "architectures": ["MyVLForConditionalGeneration"], "image_token_id": 7,
               "text_config": text, "vision_config": {"depth": 2}}
    s = parse_config(wrapper)
    assert (s.model_type, s.vision_tower, total_params(s)) == ("my_text", True, LLAMA_8B)


# --- --family-module ---

def test_family_module_file_registers_before_the_config_is_parsed(tmp_path, capsys):
    module = tmp_path / "toy_family.py"
    module.write_text(FAMILY_MODULE, encoding="utf-8")
    code, out, err = run(capsys, "--config", str(toy_config(tmp_path)), "--family-module", str(module))
    assert (code, err) == (0, "")
    assert "model_type toy_dense: 32 layers (32 full), 8.030B params" in out


def test_family_module_by_dotted_name(tmp_path, capsys, monkeypatch):
    package = tmp_path / "toy_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "families.py").write_text(FAMILY_MODULE, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    code, out, _ = run(capsys, "--config", str(toy_config(tmp_path)), "--family-module", "toy_pkg.families")
    assert code == 0 and "model_type toy_dense" in out


def test_without_the_family_module_the_model_type_is_refused(tmp_path, capsys):
    code, _, err = run(capsys, "--config", str(toy_config(tmp_path)))
    assert code == 2 and "unsupported architecture: model_type 'toy_dense'" in err


def test_family_module_that_registers_a_built_in_name_is_refused_by_name(tmp_path, capsys):
    module = tmp_path / "clash.py"
    module.write_text(FAMILY_MODULE.replace('"toy_dense"', '"llama"'), encoding="utf-8")
    code, _, err = run(capsys, "--config", str(CONFIGS / "llama-3.1-8b.json"), "--family-module", str(module))
    assert code == 2 and "clash.py" in err and "'llama' is already registered" in err


def test_missing_family_module_is_refused_by_name(tmp_path):
    with pytest.raises(ShapeError, match=r"family module '.*nowhere\.py': FileNotFoundError"):
        load_family_module(tmp_path / "nowhere.py")
    with pytest.raises(ShapeError, match="family module 'no_such_family_pkg': ModuleNotFoundError"):
        load_family_module("no_such_family_pkg")


# --- best effort ---

def test_strict_refuses_an_extra_key():
    c = llama()
    c["hc_count"] = 4
    with pytest.raises(ShapeError, match="'hc_count'"):
        parse_config(c)


def test_best_effort_warns_about_every_extra_key_and_keeps_the_count():
    c = llama()
    c["hc_count"], c["mystery_scale"] = 4, 2.0
    with pytest.warns(ShapeWarning, match=r"'hc_count', 'mystery_scale' \(model_type llama\) are not understood"):
        s = parse_config(c, best_effort=True)
    assert total_params(s) == LLAMA_8B
    assert any(note.startswith("best effort: config keys 'hc_count'") for note in s.assumed)


def test_best_effort_still_refuses_what_is_not_an_unread_key():
    c = llama()
    c["attention_bias"] = True
    with pytest.raises(ShapeError, match="'attention_bias' = true is not implemented"):
        parse_config(c, best_effort=True)


def test_best_effort_parses_an_unknown_llama_style_model_type_as_generic_dense():
    c = llama()
    c["model_type"] = "made_up_arch"
    with pytest.warns(ShapeWarning) as caught:
        s = parse_config(c, best_effort=True)
    messages = [str(w.message) for w in caught]
    assert any("'made_up_arch' is not a known family; it was parsed as a generic" in m for m in messages)
    assert any("'pretraining_tp'" in m for m in messages)  # the generic parser leaves it unread
    assert total_params(s) == LLAMA_8B
    assert len([note for note in s.assumed if note.startswith("best effort:")]) == 2


def test_best_effort_refuses_an_unknown_model_type_without_the_dense_keys():
    c = llama()
    c["model_type"] = "made_up_arch"
    del c["intermediate_size"]
    with pytest.raises(ShapeError, match="without intermediate_size"):
        parse_config(c, best_effort=True)


def test_strict_refuses_an_unknown_llama_style_model_type():
    c = llama()
    c["model_type"] = "made_up_arch"
    with pytest.raises(ShapeError, match="unsupported architecture: model_type 'made_up_arch'"):
        parse_config(c)


def test_cli_best_effort_prints_the_warning_on_stderr(tmp_path, capsys):
    c = llama()
    c["hc_count"] = 4
    path = tmp_path / "config.json"
    path.write_text(json.dumps(c), encoding="utf-8")
    code, _, err = run(capsys, "--config", str(path))
    assert code == 2 and "'hc_count'" in err
    code, out, err = run(capsys, "--config", str(path), "--best-effort")
    assert code == 0 and "gpu-lab sol: warning: best effort: config keys 'hc_count'" in err
    assert "best effort: config keys 'hc_count'" in out  # also listed under the report's assumptions
