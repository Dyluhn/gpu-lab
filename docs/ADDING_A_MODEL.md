# Adding a model family to modelshape

`modelshape` turns a Hugging Face `config.json` into a `ModelShape` and exact per-class parameter counts; `gpu-lab sol`
builds its floors on it. It is fail-closed: every config key is either read by the family's parser or listed as known
not to change the shape, and anything else is refused by name. A wrong count looks exactly like a right one, so a family
counts as supported only when a fixture reproduces the checkpoint's parameter count **exactly**.

## 1. Get the config and the true count

```sh
curl -sL https://huggingface.co/<org>/<repo>/resolve/main/config.json -o tests/fixtures/configs/<name>.json
curl -s 'https://huggingface.co/api/models/<org>/<repo>?expand[]=safetensors&expand[]=sha'
```

Keep the config byte for byte, and note the repo id and the revision (`sha`). The API's `safetensors.parameters` gives the
parameter count per dtype. Two things to check before you take it as the target:

- **Non-language tensors.** `total_params` covers the language model: embedding, layers, final norm and head (a tied
  head is counted once). It leaves out the vision and audio towers, and `mtp_params` covers multi-token-prediction layers
  separately. Subtract those tensors from the API total. To find them, read each shard's safetensors header: the first
  8 bytes are a little-endian header length, then a JSON map of tensor name to `dtype` and `shape`. An HTTP `Range`
  request is enough, so you don't download the weights. Sum the shapes by name prefix (`model.visual.`,
  `model.vision_tower.`, `mtp.`, ...).
- **Non-weights.** Integer constants (e.g. `I64` hash tables) are not weights. Quantization scales are not model
  parameters. A checkpoint that stores a duplicate of a shared tensor counts it twice.

Write down each subtraction. It goes in the test comment.

## 2. Parse it

If an existing parser in `gpu_lab/modelshape/families.py` already describes the layout, add the model_type to `FAMILIES`
(and to `WRAPPERS` for a multimodal config with a `text_config`). If not, write a parser. It takes a `ConfigKeys`, reads
the shape-setting keys with `c.integer`, `c.flag`, `c.false` (a switch whose true side is not implemented),
`c.null` (only null is understood) or `c.get`, and returns `make_shape(c, layers)`. Then list the keys that don't change
any tensor (routing constants, dropouts, softcaps) as the family's known keys, each with a comment saying why. If a
layout variant isn't verified, refuse it with `ShapeError`; don't guess. If the count needs a tensor kind that
`gpu_lab/modelshape/shape.py` lacks, add a field with a default so existing shapes don't change.

To add a family from outside the repo, without editing `families.py`, call `register_family()`:

```python
# my_families.py
from gpu_lab.modelshape import GQA, DenseMLP, Layer, make_shape, register_family


def parse_my_dense(c):
    """Every layer: full GQA, a gated dense MLP, two norms; no biases."""
    c.false("attention_bias")
    attention = GQA(c.integer("num_attention_heads"), c.integer("num_key_value_heads"), c.integer("head_dim"),
                    window=None, output_gate=False, qk_norm=False)
    layer = Layer(attention, DenseMLP(c.integer("intermediate_size")), n_norms=2)
    return make_shape(c, [layer] * c.integer("num_hidden_layers"))


# known_keys: keys this family carries that change no tensor. defaults: keys the config class fills in when
# config.json leaves them out (each is recorded in ModelShape.assumed).
register_family("my_dense", parse_my_dense, known_keys={"pretraining_tp"}, defaults={"attention_bias": False})
```

```sh
gpu-lab sol --family-module my_families.py --config config.json --machine machine.json \
    --phase decode --batch 1 --context 4096 --compute-dtype fp16
```

`--family-module` also takes a dotted module name on `PYTHONPATH` (`--family-module mypkg.families`), and you can repeat
it. Registering a model_type that already exists, built-in or wrapper, is refused unless you pass `replace=True`.
`text_wrapper="my_vl"` (plus `wrapper_keys=...`) also registers the multimodal model_type whose `text_config` is this
family.

`--best-effort` (or `parse_config(..., best_effort=True)`) is for a quick look at a model nobody has verified yet. Config
keys that no parser reads print a warning instead of failing, and an unknown model_type that has `hidden_size`,
`num_hidden_layers`, `intermediate_size`, `num_attention_heads` and `vocab_size` is parsed as a generic llama-style
dense decoder, with a warning. Both show up under the report's assumptions. Don't trust a best-effort count, and don't
add a fixture from one.

## 3. Add the fixture test

In `tests/test_modelshape.py`, next to the other families:

```python
def test_my_model_param_count_matches_hf_api_minus_vision():
    # org/repo (revision 1a2b3c4d): BF16 N. Minus model.visual.* V summed from the safetensors headers: N - V
    assert total_params(shape("my-model.json")) == 12_345_678_912
```

Assert equality, not a tolerance. Say in the comment what is included (embedding, head, tied or not, MTP) and where
every subtracted number came from. Also add a refusal test: an unknown key in the family is refused with its name and
model_type, and so is any switch you refuse.

## 4. Run the tests

```sh
.venv/bin/python -m pytest -q tests/test_modelshape*.py tests/test_sol_model.py
```

If the count is off, find the tensor class that differs before you touch anything. Sum the header shapes for one layer
of each kind and compare them with `layer_params(shape.layers[i], shape.hidden_size)`. Don't adjust a formula until the
total comes out right.
