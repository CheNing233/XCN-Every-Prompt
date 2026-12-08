"""Unified local WD14 Image Tagger engine supporting both .onnx and .safetensors (timm) models.

Mirrors wd14_batch_tagger's dual-backend architecture while placing model loading & unloading
under xcn_every_prompt's central serial ModelLifecycleManager so VRAM is guaranteed free
before LLM inference or ComfyUI image generation.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from ..config import ConfigManager, get_config_manager
from ..lifecycle import ModelLifecycleManager, get_lifecycle_manager
from ..prompt_ops import escape_danbooru_brackets

logger = logging.getLogger("xcn_every_prompt.wd14")

CATEGORY_DEFAULTS = {
    -1: "general",
    0: "general",
    1: "artist",
    2: "copyright",
    3: "character",
    4: "character",
    5: "meta",
    9: "rating",
}


def read_wd14_tags(csv_path: Path) -> Tuple[List[str], List[int]]:
    tags: List[str] = []
    categories: List[int] = []
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not {"name", "category"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Tags CSV {csv_path.name} must contain 'name' and 'category' columns")
        for row in reader:
            name = (row.get("name") or "").strip()
            if not name:
                raise ValueError(f"Missing tag name at CSV line {reader.line_num}")
            tags.append(name)
            try:
                categories.append(int(row["category"]))
            except (ValueError, TypeError):
                categories.append(-1)
    if not tags:
        raise ValueError(f"Tags CSV {csv_path.name} contains no tags")
    return tags, categories


def _resolve_safetensors_config(model_path: Path, tag_count: int) -> Dict[str, Any]:
    from safetensors import safe_open  # type: ignore

    config_path = model_path.with_suffix(".json")
    if config_path.is_file():
        with config_path.open("r", encoding="utf-8-sig") as f:
            config = json.load(f)
    else:
        with safe_open(str(model_path), framework="pt", device="cpu") as f:
            shapes = {key: tuple(f.get_slice(key).get_shape()) for key in f.keys()}
        block_count = len({key.split(".")[1] for key in shapes if key.startswith("blocks.")})
        if (
            shapes.get("patch_embed.proj.weight") != (1024, 3, 14, 14)
            or shapes.get("pos_embed") != (1, 1025, 1024)
            or block_count != 24
            or "blocks.0.mlp.fc1_g.weight" not in shapes
        ):
            raise ValueError(
                f"Cannot infer safetensors architecture for {model_path.name}. "
                f"Place {config_path.name} alongside the model."
            )
        config = {
            "architecture": "eva02_large_patch14_448",
            "num_classes": shapes.get("head.weight", (0,))[0],
            "global_pool": "avg",
            "model_args": {"img_size": 448, "ref_feat_shape": [32, 32]},
            "pretrained_cfg": {
                "input_size": [3, 448, 448],
                "interpolation": "bicubic",
                "crop_pct": 1.0,
                "mean": [0.5, 0.5, 0.5],
                "std": [0.5, 0.5, 0.5],
            },
        }
    if not isinstance(config, dict) or not isinstance(config.get("architecture"), str):
        raise ValueError("Safetensors JSON must specify a valid timm architecture")
    if config.get("num_classes", tag_count) != tag_count:
        raise ValueError(f"Model num_classes ({config.get('num_classes')}) != CSV tags ({tag_count})")
    if config.get("color_order", "bgr") not in ("bgr", "rgb"):
        raise ValueError("color_order must be 'bgr' or 'rgb'")
    return config


def normalize_to_pil(image: Any) -> Image.Image:
    """Accept PIL.Image, file Path/str, ComfyUI torch Tensor [B,H,W,C]/[H,W,C], or numpy array."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)):
        return Image.open(str(image)).convert("RGB")

    # Torch Tensor or numpy ndarray
    if hasattr(image, "detach") and hasattr(image, "cpu"):
        arr = image.detach().cpu().numpy()
    else:
        arr = np.asarray(image)

    if arr is None or arr.size == 0:
        raise ValueError("Empty image input")
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"Unsupported image shape: {arr.shape}")
    if arr.shape[-1] == 4:
        arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _pad_square(img: Image.Image, target_size: int) -> Image.Image:
    ratio = target_size / max(img.size)
    new_size = (max(1, int(img.size[0] * ratio)), max(1, int(img.size[1] * ratio)))
    resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.BICUBIC)
    resized = img.resize(new_size, resample)
    square = Image.new("RGB", (target_size, target_size), (255, 255, 255))
    square.paste(resized, ((target_size - new_size[0]) // 2, (target_size - new_size[1]) // 2))
    return square


class WD14TaggerEngine:
    """Unified WD14 tagger governed by ModelLifecycleManager."""

    SLOT_NAME = "wd14"

    def __init__(
        self,
        config_manager: Optional[ConfigManager] = None,
        lifecycle: Optional[ModelLifecycleManager] = None,
    ) -> None:
        self.config_manager = config_manager or get_config_manager()
        self.lifecycle = lifecycle or get_lifecycle_manager()
        self._state: Dict[str, Any] = {}
        self.lifecycle.register_unloader(self.SLOT_NAME, self.unload)

    def unload(self) -> None:
        """Drop active ONNX session or PyTorch model immediately."""
        model_obj = self._state.get("session")
        backend = self._state.get("backend")
        if model_obj is not None and backend == "torch":
            try:
                model_obj.to("cpu")
            except Exception:
                pass
        self._state.clear()

    def resolve_model(self, model_name: Optional[str] = None) -> Dict[str, Any]:
        models = self.config_manager.discover_tagger_models()
        if not models:
            raise FileNotFoundError(
                "No WD14 models (.onnx / .safetensors with matching .csv) found in models/tagger or ComfyUI tagger folders."
            )
        target = (model_name or "").strip()
        if not target:
            target = (self.config_manager.get()["tagger"].get("model") or "").strip()
        if target:
            for m in models:
                if target.casefold() in (m["name"].casefold(), Path(m["name"]).stem.casefold(), m["path"].casefold()):
                    return m
        return models[0]

    def _ensure_loaded(self, model_info: Dict[str, Any], use_gpu: bool) -> None:
        model_path = Path(model_info["path"])
        csv_path = Path(model_info["csv_path"])
        sig = (
            str(model_path),
            model_path.stat().st_mtime_ns,
            model_path.stat().st_size,
            bool(use_gpu),
        )
        if self._state.get("sig") == sig and self._state.get("session") is not None:
            return

        self.unload()
        tags, categories = read_wd14_tags(csv_path)

        if model_path.suffix.lower() == ".safetensors":
            import timm  # type: ignore
            import torch  # type: ignore
            from safetensors.torch import load_file  # type: ignore
            from timm.data import resolve_data_config  # type: ignore

            cfg = _resolve_safetensors_config(model_path, len(tags))
            arch = cfg["architecture"]
            if not timm.is_model(arch):
                raise ValueError(f"Unknown timm architecture: {arch}")
            model_args = dict(cfg.get("model_args", {}))
            if "global_pool" in cfg:
                model_args["global_pool"] = cfg["global_pool"]
            model = timm.create_model(arch, pretrained=False, num_classes=len(tags), **model_args)
            weights = load_file(str(model_path), device="cpu")
            model.load_state_dict(weights, strict=True)
            del weights
            model.eval()
            data_config = resolve_data_config(cfg.get("pretrained_cfg", {}), model=model)
            input_size = int(data_config["input_size"][-1])
            device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
            model.to(device)
            self._state = {
                "sig": sig,
                "backend": "torch",
                "session": model,
                "data_config": data_config,
                "device": device,
                "color_order": cfg.get("color_order", "bgr"),
                "input_size": input_size,
                "tags": tags,
                "categories": categories,
                "model_name": model_path.name,
            }
            logger.info("[XCN WD14] Loaded safetensors model %s on %s", model_path.name, device)
            return

        # ONNX backend
        import onnxruntime as ort  # type: ignore

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_gpu else ["CPUExecutionProvider"]
        try:
            sess = ort.InferenceSession(str(model_path), providers=providers)
        except Exception as e:
            logger.warning("[XCN WD14] CUDAExecutionProvider unavailable, using CPU: %s", e)
            sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

        inp_meta = sess.get_inputs()[0]
        input_size = int(inp_meta.shape[1])
        self._state = {
            "sig": sig,
            "backend": "onnx",
            "session": sess,
            "input_name": inp_meta.name,
            "input_size": input_size,
            "tags": tags,
            "categories": categories,
            "model_name": model_path.name,
        }
        logger.info("[XCN WD14] Loaded ONNX model %s (size=%d)", model_path.name, input_size)

    def tag_images(
        self,
        images: List[Any],
        *,
        overrides: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run WD14 tagging on 1+ images under strict serial VRAM lifecycle control."""
        if not images:
            raise ValueError("No images provided for WD14 tagging")

        cfg = self.config_manager.get()
        tcfg = dict(cfg["tagger"])
        if overrides:
            tcfg.update({k: v for k, v in overrides.items() if v is not None})

        vcfg = cfg.get("vram", {})
        free_comfy = bool(vcfg.get("free_comfy_vram_before_load", True))
        auto_unload = bool(tcfg.get("auto_unload", True)) or bool(vcfg.get("strict_serial_unload", True))
        use_gpu = bool(tcfg.get("use_gpu", True))
        model_info = self.resolve_model(tcfg.get("model"))

        self.lifecycle.acquire(self.SLOT_NAME, model_info["name"], free_comfy_vram=free_comfy)
        try:
            self._ensure_loaded(model_info, use_gpu=use_gpu)
            return self._infer_loaded(images, tcfg, model_info["name"])
        finally:
            self.lifecycle.release(self.SLOT_NAME, unload_slot=auto_unload)

    def _infer_loaded(self, images: List[Any], tcfg: Dict[str, Any], model_name: str) -> Dict[str, Any]:
        sess = self._state["session"]
        backend = self._state["backend"]
        tags: List[str] = self._state["tags"]
        categories: List[int] = self._state["categories"]
        input_size: int = self._state["input_size"]

        replace_underscore = bool(tcfg.get("replace_underscore", True))
        escape_brackets = bool(tcfg.get("escape_brackets", True))
        sort_by_score = bool(tcfg.get("sort_by_score", False))
        thr_general = float(tcfg.get("general_threshold", 0.35))
        thr_character = float(tcfg.get("character_threshold", 0.85))
        thr_meta = float(tcfg.get("meta_threshold", 0.50))
        thr_rating = float(tcfg.get("rating_threshold", 0.50))

        exclude_raw = str(tcfg.get("exclude_tags", "") or "")
        exclude_set = {
            t.strip().lower().replace("_", " ")
            for t in exclude_raw.split(",")
            if t.strip()
        }

        all_probs: List[np.ndarray] = []
        for img_item in images:
            pil_img = normalize_to_pil(img_item)
            square = _pad_square(pil_img, input_size)
            if backend == "torch":
                import torch  # type: ignore

                inp = torch.from_numpy(np.array(square, dtype=np.float32) / 255.0).permute(2, 0, 1)
                data_config = self._state["data_config"]
                mean = inp.new_tensor(data_config["mean"]).view(3, 1, 1)
                std = inp.new_tensor(data_config["std"]).view(3, 1, 1)
                inp = ((inp - mean) / std).unsqueeze(0)
                if self._state["color_order"] == "bgr":
                    inp = inp[:, [2, 1, 0]]
                inp = inp.to(self._state["device"])
                with torch.inference_mode():
                    logits = sess(inp)
                    probs = logits.sigmoid()[0].float().cpu().numpy()
                del inp, logits
            else:
                inp = np.expand_dims(np.array(square, dtype=np.float32)[:, :, ::-1], 0)
                probs = sess.run(None, {self._state["input_name"]: inp})[0][0]
            all_probs.append(probs)

        # Merge multiple attached images by taking element-wise max probability
        merged_probs = np.max(np.stack(all_probs, axis=0), axis=0) if len(all_probs) > 1 else all_probs[0]

        scored_items: List[Tuple[str, float, str]] = []
        for idx, (raw_tag, prob) in enumerate(zip(tags, merged_probs)):
            cat_name = CATEGORY_DEFAULTS.get(categories[idx] if idx < len(categories) else -1, "general")
            if cat_name == "character":
                thr = thr_character
            elif cat_name == "meta":
                thr = thr_meta
            elif cat_name == "rating":
                thr = thr_rating
            else:
                thr = thr_general

            if float(prob) <= thr:
                continue

            canon = raw_tag.replace("_", " ").strip().lower()
            if canon in exclude_set or raw_tag.lower() in exclude_set:
                continue

            display_tag = raw_tag.replace("_", " ") if replace_underscore else raw_tag
            if escape_brackets:
                display_tag = escape_danbooru_brackets(display_tag)
            scored_items.append((display_tag, round(float(prob), 4), cat_name))

        if sort_by_score:
            scored_items.sort(key=lambda x: x[1], reverse=True)

        tag_strings = [item[0] for item in scored_items]
        return {
            "model": model_name,
            "tags_text": ", ".join(tag_strings),
            "tags": tag_strings,
            "scored": [{"tag": t, "score": s, "category": c} for t, s, c in scored_items],
            "image_count": len(images),
        }


_default_wd14: Optional[WD14TaggerEngine] = None


def get_wd14_engine() -> WD14TaggerEngine:
    global _default_wd14
    if _default_wd14 is None:
        _default_wd14 = WD14TaggerEngine()
    return _default_wd14
