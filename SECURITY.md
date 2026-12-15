# Security policy

## Reporting a vulnerability

Please do not open a public issue for security problems. Use GitHub's private reporting instead:
**Security → Report a vulnerability** on
[github.com/demartinogiuseppe/loopwise](https://github.com/demartinogiuseppe/loopwise/security/advisories/new).
You should get an answer within a week. Fixes go into the latest release only.

## Supported versions

| Version | Supported |
|---------|-----------|
| 0.1.x   | yes       |

## Loading files from others

- Adapters (`loop_adapter.safetensors`) and full looped models (`loop_model.safetensors`) are `safetensors`
  files: tensors only, loading them does not execute code.
- `loop_config.json` and `base_config.json` are JSON. Values that could select code (dtype, attention
  implementation, `auto_map`) are validated or ignored when loading.
- Training checkpoints (`ckpt.pt`) are pickles and are loaded with `torch.load(weights_only=True)`. Only resume
  from checkpoints you made yourself.
- An adapter names its base model (`base_model_name_or_path`), which is downloaded from the Hugging Face Hub.
  Check it before loading an adapter from an unknown source, and do not pass `trust_remote_code=True` for it.
