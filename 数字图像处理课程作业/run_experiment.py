"""Run the puppy VAE and three controlled PixArt-alpha generations."""
import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import gguf
import numpy as np
import torch
from PIL import Image, ImageOps
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, PixArtAlphaPipeline, PixArtTransformer2DModel
from transformers import T5Config, T5EncoderModel, T5Tokenizer
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent
BASE = ("PixArt-alpha/PixArt-XL-2-1024-MS", "b89adadeccd9ead2adcb9fa2825d3fabec48d404")
DIT = ("PixArt-alpha/PixArt-XL-2-256x256", "5943a94f78ebef0bcd04b6ea85d888220d696836")
T5 = ("city96/t5-v1_1-xxl-encoder-gguf", "005a6ea51a7d0b84d677b3e633bb52a8c85a83d9")
SIZE, SEED, STEPS, CFG = 256, 42, 20, 4.5
PROMPT = "An expanse of blue ocean, a golden sandy beach, and a sunset with orange hues."
PROMPTS = (PROMPT, "", PROMPT.replace("orange", "purple"))
LABELS = ("A", "B", "C")


def component(repo, filename):
    identifier, revision = repo
    return Path(hf_hub_download(identifier, filename=filename, revision=revision))


def folder(repo, filenames):
    files = [component(repo, filename) for filename in filenames]
    return files[0].parent


def write_json(output, name, data):
    (output / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def get_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    torch.set_num_threads(min(torch.get_num_threads(), 6))
    return "cpu"


def load_vae(device):
    path = folder(BASE, ["vae/config.json", "vae/diffusion_pytorch_model.safetensors"])
    return AutoencoderKL.from_pretrained(path, torch_dtype=torch.float32).to(device).eval()


@torch.inference_mode()
def reconstruct(output, device):
    with Image.open(ROOT / "inputs" / "puppy.jpg") as source:
        source = ImageOps.exif_transpose(source).convert("RGB")
        input_image = ImageOps.fit(source, (SIZE, SIZE), method=Image.Resampling.LANCZOS)
        source_size = source.size
    pixels = np.asarray(input_image)
    x = torch.from_numpy(pixels.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)[None].to(device)
    vae = load_vae(device)
    latent = vae.encode(x).latent_dist.mode()
    decoded = vae.decode(latent).sample
    if not torch.isfinite(decoded).all().item():
        raise FloatingPointError("Non-finite VAE reconstruction")
    rgb = ((decoded[0].permute(1, 2, 0).cpu().numpy() / 2 + .5).clip(0, 1) * 255).round().astype(np.uint8)
    difference = np.abs(rgb.astype(np.float64) - pixels)
    mse = float(np.mean((difference / 255) ** 2))
    input_image.save(output / "vae_input.png")
    Image.fromarray(rgb).save(output / "vae_reconstruction.png")
    Image.fromarray((difference * 4).clip(0, 255).astype(np.uint8)).save(output / "vae_abs_error_x4.png")
    np.save(output / "vae_latent.npy", latent.cpu().numpy(), allow_pickle=False)
    stats = {"source_size": list(source_size), "input": list(x.shape), "latent": list(latent.shape),
             "decoded": list(decoded.shape), "mse": mse, "psnr": -10 * math.log10(mse),
             "mae_0_255": float(difference.mean()), "device": device, "dtype": "float32"}
    write_json(output, "vae_metrics.json", stats)
    print("VAE", stats, flush=True)


@torch.inference_mode()
def encode_prompts(output, device):
    tokenizer_path = folder(BASE, ["tokenizer/spiece.model", "tokenizer/tokenizer_config.json",
                                   "tokenizer/added_tokens.json", "tokenizer/special_tokens_map.json"])
    tokenizer = T5Tokenizer.from_pretrained(tokenizer_path)
    config = T5Config.from_pretrained(component(BASE, "text_encoder/config.json").parent)
    with init_empty_weights():
        encoder = T5EncoderModel(config)
    encoder.eval()
    gguf_file = component(T5, "t5-v1_1-xxl-encoder-Q5_K_M.gguf")
    reader = gguf.GGUFReader(str(gguf_file))
    tensors = {t.name: t for t in reader.tensors}
    names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.T5, config.num_layers)
    parameter_shapes = {n: p.shape for n, p in encoder.named_parameters(remove_duplicate=False)}
    dtype = torch.bfloat16 if device in ("mps", "cuda") else torch.float32

    def place(fullname):
        tensor = tensors[names.get_name(fullname, try_suffixes=(".weight",))]
        array = gguf.quants.dequantize(tensor.data, tensor.tensor_type)
        value = torch.from_numpy(np.asarray(array, dtype=np.float32).copy()).to(device, dtype)
        if value.shape != parameter_shapes[fullname]:
            raise ValueError(f"GGUF tensor size mismatch: {fullname}")
        set_module_tensor_to_device(encoder, fullname, device, value=value, dtype=dtype)

    place("shared.weight")
    encoder.encoder.embed_tokens.weight = encoder.shared.weight
    place("encoder.final_layer_norm.weight")
    for number, block in enumerate(encoder.encoder.block):
        parameters = [f"encoder.block.{number}.{name}" for name, _ in block.named_parameters()]

        def load_block(module, args, parameters=parameters):
            for name in parameters:
                place(name)

        def release_block(module, args, result, parameters=parameters, number=number):
            for name in parameters:
                set_module_tensor_to_device(encoder, name, "meta")
            if device == "mps":
                torch.mps.empty_cache()
            elif device == "cuda":
                torch.cuda.empty_cache()
            print(f"T5 block {number + 1}/{config.num_layers}", flush=True)

        block.register_forward_pre_hook(load_block)
        block.register_forward_hook(release_block)

    inputs = tokenizer(list(PROMPTS), max_length=120, padding="max_length", truncation=True, return_tensors="pt")
    hidden = encoder(**inputs.to(device)).last_hidden_state
    if not torch.isfinite(hidden).all().item():
        raise FloatingPointError("Non-finite T5 embeddings")
    torch.save({"hidden": hidden.float().cpu(), "mask": inputs.attention_mask.cpu()}, output / "text_embeddings.pt")
    stats = {"shape": list(hidden.shape), "non_padding_tokens": inputs.attention_mask.sum(1).tolist(),
             "max_length": 120, "prompts": list(PROMPTS),
             "A_C_embedding_mae": float((hidden[0].float() - hidden[2].float()).abs().mean().item()), "quantization": "Q5_K_M", "dtype": str(dtype), "device": device}
    write_json(output, "text_encoding.json", stats)
    print("T5", stats, flush=True)


@torch.inference_mode()
def generate(output, device):
    transformer_path = folder(DIT, ["transformer/config.json", "transformer/diffusion_pytorch_model.safetensors"])
    transformer = PixArtTransformer2DModel.from_pretrained(transformer_path, torch_dtype=torch.float32).eval()
    scheduler_path = component(BASE, "scheduler/scheduler_config.json").parent
    scheduler = DPMSolverMultistepScheduler.from_pretrained(scheduler_path)
    pipe = PixArtAlphaPipeline(tokenizer=None, text_encoder=None, vae=load_vae(device),
                               transformer=transformer, scheduler=scheduler).to(device)
    pipe.set_progress_bar_config(disable=True)
    data = torch.load(output / "text_embeddings.pt", weights_only=True, map_location="cpu")
    embeddings = data["hidden"].to(device)
    masks = data["mask"].to(device)
    side = SIZE // pipe.vae_scale_factor
    noise = torch.randn((1, transformer.config.in_channels, side, side),
                        generator=torch.Generator(device="cpu").manual_seed(SEED))
    np.save(output / "initial_noise.npy", noise.numpy(), allow_pickle=False)
    runs = []
    for index, (label, prompt) in enumerate(zip(LABELS, PROMPTS)):
        x = noise.clone().to(device)
        digest = sha(x)
        start = time.perf_counter()
        image = pipe(
            prompt_embeds=embeddings[index:index+1], prompt_attention_mask=masks[index:index+1],
            negative_prompt=None, negative_prompt_embeds=embeddings[1:2], negative_prompt_attention_mask=masks[1:2],
            latents=x, height=SIZE, width=SIZE, num_inference_steps=STEPS, guidance_scale=CFG,
            clean_caption=False, use_resolution_binning=False,
        ).images[0]
        elapsed = time.perf_counter() - start
        if image.getbbox() is None:
            raise FloatingPointError(f"Generation {label} returned a black image")
        filename = f"generation_{label}.png"
        image.save(output / filename)
        runs.append(dict(label=label, prompt=prompt, filename=filename, seed=SEED, steps=STEPS, cfg=CFG,
                         noise_shape=list(noise.shape), noise_sha256=digest, seconds=round(elapsed, 2)))
        print(f"Generated {label} in {elapsed:.2f}s", flush=True)
    assert len({run["noise_sha256"] for run in runs}) == 1
    write_json(output, "generation_runs.json", {"model": DIT[0], "revision": DIT[1],
               "sampler": type(scheduler).__name__, "device": device, "dtype": "float32",
               "size": [SIZE, SIZE], "platform": platform.platform(), "runs": runs})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("vae", "encode", "generate"))
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = args.device or get_device()
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 6))
    {"vae": reconstruct, "encode": encode_prompts, "generate": generate}[args.stage](args.output, device)


if __name__ == "__main__":
    main()
