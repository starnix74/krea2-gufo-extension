# krea2-gufo-extension

Native ROCm/HIP **Krea 2 (Turbo & Raw)** image generation extension for [Gufo](https://github.com/gufo-org/gufo), tuned for AMD RDNA 3.5 (`gfx1151` / Strix Halo).

## Sample Output

![Krea 2 Turbo generated on AMD Strix Halo gfx1151 with krea2-gufo-extension](assets/sample_denim_jacket.jpg)

> **Prompt:** `A candid street photograph of an old vintage denim jacket hanging on a weathered wooden chair in warm afternoon sunlight, 35mm film grain`  
> **Settings:** `Krea-2-Turbo` (BF16, lossless), `1024×1024`, `8 steps`, `seed 42` — **31.4 s** warm on AMD Strix Halo (`gfx1151`)

---

## Performance (`1024×1024`, 8 steps, Krea 2 Turbo on `gfx1151`)

| Runtime / Mode | Prompt | Denoise (8 steps) | VAE | **Total (warm)** | Resident VRAM | Speedup vs. Unsloth |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch Diffusers (`bf16`, ROCm) | 0.85 s | 146.0 s | *(MIOpen JIT)* | > 150 s | ~33 GiB | 0.4× |
| Unsloth Studio | — | — | — | ~60 s | — | 1.0× |
| **Gufo `krea2` BF16 (default)** | **78 ms** | **30.8–31.4 s** | **479 ms** | **~31.4–31.9 s** | 31.4 GiB | **~1.9×** (lossless) |
| **Gufo `krea2` W8A8 INT8 (`--krea2-quant int8`)** | **78 ms** | 35.0 s | 468 ms | **35.5 s** | **20.1 GiB** (−11.3 GiB) | **~1.7×** |
| **Gufo `krea2` BF16 + LoRA (`darkbrush`, r=32)** | 78 ms | **31.1 s** | 479 ms | **~31.7 s** | 31.4 GiB | **0% runtime overhead** |

## Numerical Parity vs. `diffusers.Krea2Pipeline`

Verified layer-by-layer on identical prompt & initial latent noise (`seed 42`, `1024×1024`):

| Stage | Cosine Similarity |
|---|---:|
| 36-layer Qwen3-VL text encoder (zero-padding compact pass) | `0.999945` |
| `Krea2TextFusion` (layerwise + projector + refiner) | `0.999989` |
| `Krea2TransformerBlock` 0 (`dit.step0.block.0`) | `0.999990` |
| `Krea2TransformerBlock` 27 (`dit.step0.block.27`) | `0.999757` |
| `Krea2FinalLayer` output velocity (`dit.step0.velocity`) | `0.999889` |
| W8A8 INT8 vs. BF16 (`dit.step0.velocity`) | `0.998368` |

## Architecture & Kernel Highlights

- **Zero-padding Qwen3-VL text encoding:** Runs `[prefix | prompt | suffix]` without middle padding (mathematically equivalent to Diffusers' cumulative-valid-token `position_ids`), cutting prompt encoding to **78 ms** (~11× faster than PyTorch).
- **Cached Text Fusion & 3D RoPE:** Runs `Krea2TextFusion` (2 layerwise + projector + 2 refiner blocks) and `Krea2TextProjection` once per prompt instead of every denoising step.
- **RDNA 3.5 BF16 & INT8 WMMA Kernels (0 VGPR spills):**
  - `DenseProjection` + fused `GatedProjection` (SwiGLU + `PackDense16` output) on `v_wmma_f32_16x16x16_bf16_w32`.
  - Native 4:1 GQA FlashAttention-2 (`FusedAttentionGqa`) using BF16 WMMA for both `QK^T` and `P@V`, hardware `exp2f`, bank-conflict-free LDS, and fused `sigmoid(gate)` epilogue.
  - Fused `ZeroRmsRotary128` directly into head-major layout and fused `GateResidualZeroRmsModulate6144`.
  - Optional per-row symmetric W8A8 INT8 WMMA (`--krea2-quant int8`, `v_wmma_i32_16x16x16_iu8_w32`) on the 28 DiT blocks, saving **11.3 GiB VRAM**.
- **Native LoRA, Reference Edits, Img2Img & Single-File ComfyUI DiT Override:**
  - Supports `--lora name=path.safetensors`, `/sdapi/v1/loras`, Diffusers and ComfyUI PEFT/DoRA adapters (`transformer_blocks.*` and `blocks.*` / `txtfusion.*`, verified with `krea/Krea-2-LoRA-darkbrush`, 264 targets, as well as ComfyUI-layout LoRAs), `init_image` + `strength` img2img, and CFG (`guidance_scale`) for Krea 2 Raw.
  - Supports multi-reference image editing via `POST /v1/images/edits` (1–3 reference images, capped to `1024×1024` preserving aspect ratio, aligned to 16 px, with 3-axis Flux RoPE `t = 1 + r`).
  - Supports `--krea2-transformer /path/to/dit.safetensors` to swap only the DiT weights with any Diffusers or ComfyUI single-file checkpoint (`model.diffusion_model.*`, `diffusion_model.*`, or bare `blocks.*`) while reusing the base Qwen3-VL text encoder, tokenizer, and VAE without duplicating files.

## Build

Requires Gufo `>= 0.3.73` with ROCm/HIP (`gfx1151`):

```bash
cmake -S /path/to/gufo -B /path/to/gufo/build/krea2-release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=OFF \
  -DENGINE_ENABLE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DGUFO_EXTENSIONS="krea2;qwen_image_21" \
  -DGUFO_EXTENSIONS_FROM_LOCK=OFF \
  -DGUFO_EXTENSION_DIRS=/path/to/krea2-gufo-extension
cmake --build /path/to/gufo/build/krea2-release --target gufo
```

## Serve

```bash
# Lossless BF16 (~31.4 s warm, 31.4 GiB VRAM):
gufo serve image \
  -m /path/to/Krea-2-Turbo \
  --served-model-name "Krea-2-Turbo" \
  --krea2-quant bf16 \
  --lora darkbrush=/path/to/darkbrush.safetensors \
  -i 127.0.0.1 -p 8094

# VRAM-saving W8A8 INT8 (35.5 s warm, 20.1 GiB VRAM):
gufo serve image \
  -m /path/to/Krea-2-Turbo \
  --served-model-name "Krea-2-Turbo" \
  --krea2-quant int8 \
  -i 127.0.0.1 -p 8094

# Swap in a ComfyUI / Diffusers single-file DiT checkpoint (reusing base text encoder + VAE):
gufo serve image \
  -m /path/to/Krea-2-Turbo \
  --krea2-transformer /path/to/custom-krea2-dit.safetensors \
  --served-model-name "Krea-2-Custom" \
  --krea2-quant bf16 \
  -i 127.0.0.1 -p 8094
```

### Reference Image Editing (`POST /v1/images/edits`)

Pass 1–3 reference images with an edit LoRA (e.g. from the **Krea 2 Identity Edit v2 + General Edit v2** release):

- **`krea2_general_edit_v2.safetensors`** — general instruction-based editing (describe the change and briefly anchor what to keep, e.g. *"Change the blue denim jacket on the wooden chair to a red leather jacket, keeping the same chair, wire hanger, lighting, and background"*).
- **`krea2_identity_edit_v2.safetensors`** — identity-preserving editing (provide one photo of a person and place them into a new scene, pose, or outfit while keeping their likeness).

```bash
gufo serve image \
  -m /path/to/Krea-2-Turbo \
  --krea2-transformer /path/to/turbo.safetensors \
  --krea2-quant bf16 \
  --lora general_edit=/path/to/krea2_general_edit_v2.safetensors \
  --lora identity_edit=/path/to/krea2_identity_edit_v2.safetensors \
  -i 127.0.0.1 -p 8094

curl -X POST http://127.0.0.1:8094/v1/images/edits \
  -F "model=Krea-2-Turbo" \
  -F "prompt=Change the blue denim jacket on the wooden chair to a red leather jacket, keeping the same chair, wire hanger, lighting, and background" \
  -F "size=1024x1024" \
  -F "steps=8" \
  -F "seed=42" \
  -F 'loras=[{"name":"general_edit","scale":1.0}]' \
  -F "image[]=@assets/sample_denim_jacket.jpg"
```

Tips:
- Omit `strength` (or keep `strength=1.0`) so Gufo uses semantic reference editing instead of pixel `img2img`.
- Match the output `size` to the reference image's resolution/aspect ratio because target and reference `(y, x)` RoPE coordinates align directly.
- Describe **only the variation** plus a short *"keeping ..."* anchor rather than re-describing unchanged elements.

**Measured on `gfx1151` (`1024×1024`, 1 ref, 8 steps, BF16, `krea2_general_edit_v2`, `rank=256`):** `78.2 s` total (`lora_ms=9.8 s`, `prompt_ms=2.5 s`, `denoise_ms=65.4 s`, `vae_ms=0.6 s`).

Compatible out of the box with [gufo-image-studio](https://github.com/accemlcc/gufo-image-studio) (`/v1/images/generations`, `/v1/images/edits`, `/sdapi/v1/loras`, `/health`).

## License

MIT (see [LICENSE](LICENSE) and [LICENSES/gufo.txt](LICENSES/gufo.txt)).
