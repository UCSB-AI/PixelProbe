"""Model backends. Each exposes generate(image, prompt, seed, mode, in_path) -> Result.

Heavy imports (torch, diffusers, the BAGEL repo, ...) happen inside each
backend's __init__, so one env only needs the libraries of its own models.
"""
import inspect
import os
import random
import sys
from dataclasses import dataclass, field
from typing import List, Optional

from ..common import ROOT


@dataclass
class Result:
    image: Optional[object] = None          # PIL image: the answer image
    frames: Optional[List[object]] = None   # video frames (PIL), if a video model
    text: Optional[str] = None              # thinking trace / rewritten instruction / text answer
    meta: dict = field(default_factory=dict)


def _seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _accepted(fn, kwargs):
    """Keep only kwargs the pipeline's __call__ accepts (generic pipelines differ)."""
    params = inspect.signature(fn).parameters
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


def _load_pipeline(spec):
    import torch
    import diffusers
    cls = getattr(diffusers, spec.get("pipeline", "DiffusionPipeline"))
    # Load weights straight onto the GPU: staging a 14B+ model in CPU RAM first can run out
    # of host memory when several workers start at once.
    try:
        pipe = cls.from_pretrained(spec["repo"], torch_dtype=torch.bfloat16, device_map="cuda")
    except (TypeError, ValueError, NotImplementedError):
        pipe = cls.from_pretrained(spec["repo"], torch_dtype=torch.bfloat16)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


# ---------------------------------------------------------------------------
# diffusers image editing (FLUX.1 Kontext, Qwen-Image-Edit)
# ---------------------------------------------------------------------------
class DiffusersEdit:
    def __init__(self, spec):
        import torch
        self.torch, self.spec = torch, spec
        self.pipe = _load_pipeline(spec)

    def generate(self, image, prompt, seed, mode, in_path):
        kw = dict(self.spec.get("call", {}))
        kw.update(prompt=prompt,
                  image=[image] if self.spec.get("image_as_list") else image,
                  height=image.height, width=image.width,
                  generator=self.torch.Generator("cuda").manual_seed(seed))
        with self.torch.inference_mode():
            out = self.pipe(**_accepted(self.pipe.__call__, kw))
        return Result(image=out.images[0])


# ---------------------------------------------------------------------------
# diffusers image-to-video (Wan 2.2, VBVR-Wan2.2)
# ---------------------------------------------------------------------------
class DiffusersI2V:
    def __init__(self, spec):
        import torch
        self.torch, self.spec = torch, spec
        self.pipe = _load_pipeline(spec)

    def _size(self, image):
        import math
        mod = 16
        try:
            mod = self.pipe.vae_scale_factor_spatial * self.pipe.transformer.config.patch_size[1]
        except Exception:
            pass
        area, ar = self.spec.get("max_area", 480 * 832), image.height / image.width
        h = round(math.sqrt(area * ar)) // mod * mod
        w = round(math.sqrt(area / ar)) // mod * mod
        return h, w

    def generate(self, image, prompt, seed, mode, in_path):
        h, w = self._size(image)
        # No negative prompt: Wan's default one penalizes on-screen text ("字幕"),
        # which is exactly what Pool A/B answers are.
        kw = dict(self.spec.get("call", {}))
        kw.update(image=image.resize((w, h)), prompt=prompt, height=h, width=w,
                  generator=self.torch.Generator("cuda").manual_seed(seed))
        with self.torch.inference_mode():
            frames = self.pipe(**_accepted(self.pipe.__call__, kw)).frames[0]
        frames = [_to_pil(f) for f in frames]
        return Result(image=frames[-1], frames=frames, meta={"video_hw": [h, w]})


def _to_pil(f):
    from PIL import Image
    import numpy as np
    if isinstance(f, Image.Image):
        return f
    a = np.asarray(f)
    if a.dtype != np.uint8:
        a = (np.clip(a, 0, 1) * 255).round().astype(np.uint8)
    return Image.fromarray(a)


# ---------------------------------------------------------------------------
# BAGEL (official repo code in third_party/Bagel)
# ---------------------------------------------------------------------------
EDIT_HYPER = dict(cfg_text_scale=4.0, cfg_img_scale=2.0, cfg_interval=[0.0, 1.0],
                  timestep_shift=3.0, num_timesteps=50, cfg_renorm_min=0.0,
                  cfg_renorm_type="text_channel")


class Bagel:
    """Loading follows the repo's inference.ipynb. One copy per GPU (7B active)."""

    def __init__(self, spec):
        import torch
        code = str(ROOT / spec["code"])
        if not os.path.isdir(code):
            raise SystemExit("missing {}; run scripts/setup_env.sh pixelprobe-bagel".format(code))
        sys.path.insert(0, code)
        from accelerate import infer_auto_device_map, load_checkpoint_and_dispatch, init_empty_weights
        from data.transforms import ImageTransform
        from data.data_utils import add_special_tokens
        from modeling.bagel import (BagelConfig, Bagel as BagelModel, Qwen2Config,
                                    Qwen2ForCausalLM, SiglipVisionConfig, SiglipVisionModel)
        from modeling.qwen2 import Qwen2Tokenizer
        from modeling.autoencoder import load_ae
        from inferencer import InterleaveInferencer

        self.spec = spec
        path = _local_weights(spec["repo"])
        llm_config = Qwen2Config.from_json_file(os.path.join(path, "llm_config.json"))
        llm_config.qk_norm = True
        llm_config.tie_word_embeddings = False
        llm_config.layer_module = "Qwen2MoTDecoderLayer"
        vit_config = SiglipVisionConfig.from_json_file(os.path.join(path, "vit_config.json"))
        vit_config.rope = False
        vit_config.num_hidden_layers = vit_config.num_hidden_layers - 1
        vae_model, vae_config = load_ae(local_path=os.path.join(path, "ae.safetensors"))
        config = BagelConfig(visual_gen=True, visual_und=True, llm_config=llm_config,
                             vit_config=vit_config, vae_config=vae_config,
                             vit_max_num_patch_per_side=70, connector_act="gelu_pytorch_tanh",
                             latent_patch_size=2, max_latent_size=64)
        with init_empty_weights():
            lm = Qwen2ForCausalLM(llm_config)
            vit = SiglipVisionModel(vit_config)
            model = BagelModel(lm, vit, config)
            model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)
        tokenizer = Qwen2Tokenizer.from_pretrained(path)
        tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)

        # All modules on the worker's single visible GPU.
        device_map = infer_auto_device_map(
            model, max_memory={0: "160GiB"},
            no_split_module_classes=["Bagel", "Qwen2MoTDecoderLayer"])
        device_map = {k: 0 for k in device_map}
        model = load_checkpoint_and_dispatch(
            model, checkpoint=os.path.join(path, spec["ckpt"]), device_map=device_map,
            offload_buffers=True, dtype=torch.bfloat16, force_hooks=True,
            offload_folder="/tmp/offload_{}".format(os.getpid()))
        model = model.eval()
        self.inf = InterleaveInferencer(
            model=model, vae_model=vae_model, tokenizer=tokenizer,
            vae_transform=ImageTransform(1024, 512, 16), vit_transform=ImageTransform(980, 224, 14),
            new_token_ids=new_token_ids)

    def generate(self, image, prompt, seed, mode, in_path):
        _seed_all(seed)
        think = self.spec.get("think", False)
        if mode == "und":
            out = self.inf(image=image, text=prompt, understanding_output=True, think=think,
                           max_think_token_n=1000, do_sample=False)
            return Result(text=_text_of(out))
        hyper = dict(EDIT_HYPER)
        if think:
            hyper.update(max_think_token_n=1000, do_sample=False)
        out = self.inf(image=image, text=prompt, think=think, **hyper)
        return Result(image=out["image"], text=out.get("text"))


def _text_of(out):
    if isinstance(out, dict):
        return out.get("text")
    return "\n\n".join(x for x in out if isinstance(x, str))


def _local_weights(repo):
    """Weights live in $PIXELPROBE_WEIGHTS/<name> (downloaded by scripts/download_weights.sh)."""
    base = os.environ.get("PIXELPROBE_WEIGHTS", str(ROOT / "weights"))
    # HunyuanImage-3.0 needs a directory name without dots.
    path = os.path.join(base, repo.split("/")[-1].replace(".", "-"))
    if not os.path.isdir(path):
        raise SystemExit("weights not found at {}; run scripts/download_weights.sh".format(path))
    return path


# ---------------------------------------------------------------------------
# HunyuanImage 3.0 Instruct (trust_remote_code; one copy spans the worker's GPUs)
# ---------------------------------------------------------------------------
class Hunyuan3:
    def __init__(self, spec):
        from transformers import AutoModelForCausalLM
        self.spec = spec
        path = _local_weights(spec["repo"])
        moe = "flashinfer" if _has("flashinfer") else "eager"
        self.model = AutoModelForCausalLM.from_pretrained(
            path, attn_implementation="sdpa", trust_remote_code=True, dtype="auto",
            device_map="auto", moe_impl=moe, moe_drop_tokens=True)
        # The HF repo's model code reads config.model_version, but neither config.json
        # nor the config class defines it; the tokenizer only passes it through unused.
        if not hasattr(self.model.config, "model_version"):
            self.model.config.model_version = None
        self.model.load_tokenizer(path)

    def generate(self, image, prompt, seed, mode, in_path):
        cot, samples = self.model.generate_image(
            prompt=prompt, image=str(in_path), seed=seed, image_size="auto",
            use_system_prompt="en_unified", bot_task=self.spec["bot_task"],
            infer_align_image_size=True, diff_infer_steps=50, verbose=0)
        if isinstance(cot, (list, tuple)):      # generate_image returns a list of strings
            cot = "\n".join(str(c) for c in cot)
        return Result(image=samples[0], text=cot)


def _has(mod):
    import importlib.util
    return importlib.util.find_spec(mod) is not None


BACKENDS = {"diffusers_edit": DiffusersEdit, "diffusers_i2v": DiffusersI2V, "bagel": Bagel,
            "hunyuan3": Hunyuan3}


def load(spec):
    return BACKENDS[spec["backend"]](spec)
