# WD14 Tagger Models

Place `<model_name>.onnx` or `<model_name>.safetensors` (with matching `<model_name>.csv`, plus optional `<model_name>.json` for safetensors timm configs) in this folder.

By default, `xcn-every-prompt` also auto-discovers models from:
- `ComfyUI/custom_nodes/wd14_batch_tagger/models`
- `ComfyUI/custom_nodes/comfyui-wd14-tagger/models`
- Any extra directories configured in **工作台 → 角色设置**.
