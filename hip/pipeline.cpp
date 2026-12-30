#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <gufo/ext/host.hpp>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hip/memory.hpp"
#include "hip/runtime.hpp"
#include "tokenizer.hpp"

namespace gufo::models::krea2 {
namespace {

using hip::Activation;
using hip::Matrix;
using hip::Norm;
using hip::Runtime;
using Clock = std::chrono::steady_clock;

float Bf16Round(float x) {
  auto bits = std::bit_cast<std::uint32_t>(x);
  bits = (bits + 0x7fffU + ((bits >> 16) & 1U)) & 0xffff0000U;
  return std::bit_cast<float>(bits);
}

double Milliseconds(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

void Cancel(const CancellationCheck& cancelled) {
  if (cancelled && cancelled())
    throw std::runtime_error("image request cancelled");
}

Observer Prefixed(const Observer& observer, std::string prefix) {
  if (!observer.write)
    return {};
  Observer result;
  result.write = [observer, prefix](std::string_view name,
                                    std::span<const float> values, int rows,
                                    int cols) {
    observer.write(prefix + std::string(name), values, rows, cols);
  };
  result.include = [observer, prefix](std::string_view name) {
    return observer.Wants(prefix + std::string(name));
  };
  return result;
}

Matrix Concat(Runtime& rt, std::initializer_list<Matrix> values) {
  return rt.Concat(std::span(values.begin(), values.size()));
}

constexpr std::string_view kPromptPrefix =
    "<|im_start|>system\nDescribe the image by detailing the color, shape, "
    "size, texture, quantity, text, spatial relationships of the objects and "
    "background:<|im_end|>\n<|im_start|>user\n";
constexpr std::string_view kPromptSuffix = "<|im_end|>\n<|im_start|>assistant\n";
constexpr int kMaxSequenceLength = 512;

struct EncodedPrompt {
  /// Stacked tapped layers in [tokens * 12, 2560] layout (padding omitted!).
  Matrix stacked_layers;
  int tokens{0};
};

// Encodes prompt through Qwen3-VL text backbone (skipping vision & middle PAD,
// mathematically identical to Diffusers' cumulative-valid-token position_ids!).
EncodedPrompt EncodePrompt(Runtime& rt, const Weights& weights,
                           const Tokenizer& tokenizer,
                           std::string_view prompt_text,
                           const CancellationCheck& cancelled,
                           const Observer& observer) {
  const auto prefix_ids = tokenizer.Encode(kPromptPrefix);
  const auto suffix_ids = tokenizer.Encode(kPromptSuffix);
  const int drop = static_cast<int>(prefix_ids.size());
  const int suffix_len = static_cast<int>(suffix_ids.size());

  std::string full_prefix_prompt(kPromptPrefix);
  full_prefix_prompt.append(prompt_text);
  auto ids = tokenizer.Encode(full_prefix_prompt);
  const std::size_t max_body =
      static_cast<std::size_t>(kMaxSequenceLength + drop - suffix_len);
  if (ids.size() > max_body)
    ids.resize(max_body);
  ids.insert(ids.end(), suffix_ids.begin(), suffix_ids.end());

  const int total_tokens = static_cast<int>(ids.size());
  const std::string prefix = weights.TextEncoderPrefix();
  auto x = rt.Embed(rt.Weight(prefix + "embed_tokens.weight"), ids);

  // 1D RoPE (T == H == W == token index for text, theta=5000000, head_dim=128).
  std::vector<float> frequencies(static_cast<std::size_t>(total_tokens) * 128);
  for (int token = 0; token < total_tokens; ++token) {
    for (int pair = 0; pair < 64; ++pair) {
      const double angle =
          static_cast<double>(token) /
          std::pow(5000000.0, static_cast<double>(pair) / 64.0);
      frequencies[(static_cast<std::size_t>(token) * 64 + pair) * 2] =
          static_cast<float>(std::cos(angle));
      frequencies[(static_cast<std::size_t>(token) * 64 + pair) * 2 + 1] =
          static_cast<float>(std::sin(angle));
    }
  }
  const auto rope = rt.UploadFloat(frequencies, total_tokens, 128);
  std::vector<int> limits(total_tokens);
  std::iota(limits.begin(), limits.end(), 1);
  rt.Observe(observer, "text.embedding", x);

  const auto& select_layers = weights.TextSelectLayers();
  const int max_select =
      *std::max_element(select_layers.begin(), select_layers.end());
  // hidden_states[0] = embed, hidden_states[k] = output after layer (k - 1).
  std::vector<Matrix> tapped(select_layers.size());
  const auto capture_if_needed = [&](int hs_idx, const Matrix& state) {
    for (std::size_t i = 0; i < select_layers.size(); ++i) {
      if (select_layers[i] == hs_idx) {
        tapped[i] = state.Slice(drop, total_tokens - drop);
      }
    }
  };
  capture_if_needed(0, x);

  const int run_layers = std::min(36, max_select);
  for (int layer = 0; layer < run_layers; ++layer) {
    Cancel(cancelled);
    const auto p = prefix + "layers." + std::to_string(layer);
    const auto norm = rt.Normalize(x, Norm::kRms, p + ".input_layernorm", 1e-6F);
    const auto q = rt.Rope(
        rt.Normalize(rt.Linear(norm, p + ".self_attn.q_proj")
                         .Reshape(total_tokens * 32, 128),
                     Norm::kRms, p + ".self_attn.q_norm", 1e-6F)
            .Reshape(total_tokens, 4096),
        32, 128, rope, 2);
    const auto k = rt.Rope(
        rt.Normalize(rt.Linear(norm, p + ".self_attn.k_proj")
                         .Reshape(total_tokens * 8, 128),
                     Norm::kRms, p + ".self_attn.k_norm", 1e-6F)
            .Reshape(total_tokens, 1024),
        8, 128, rope, 2);
    const auto v = rt.Linear(norm, p + ".self_attn.v_proj");
    x = rt.Add(x, rt.Linear(rt.Attention(q, k, v, 32, 8, 128, limits),
                            p + ".self_attn.o_proj"));
    const auto norm2 =
        rt.Normalize(x, Norm::kRms, p + ".post_attention_layernorm", 1e-6F);
    x = rt.Add(x, rt.Linear(rt.GatedLinear(norm2, p + ".mlp.gate_proj",
                                           p + ".mlp.up_proj"),
                            p + ".mlp.down_proj"));
    capture_if_needed(layer + 1, x);
  }
  for (std::size_t i = 0; i < tapped.size(); ++i) {
    if (!tapped[i].data)
      throw std::logic_error("missing tapped text encoder hidden state");
  }

  EncodedPrompt out;
  out.tokens = total_tokens - drop;
  out.stacked_layers = rt.StackTextLayers(tapped);
  rt.Observe(observer, "text.stacked", out.stacked_layers);
  return out;
}

// Run Krea2TextFusion + Krea2TextProjection ONCE per prompt (cached across steps).
Matrix FuseAndProjectText(Runtime& rt, const EncodedPrompt& encoded,
                          const CancellationCheck& cancelled,
                          const Observer& observer) {
  constexpr int kLayers = 12;
  constexpr int kTextHeads = 20;
  constexpr int kTextDim = 2560;
  auto h = encoded.stacked_layers;

  // 1. Two layerwise blocks attending across the 12 tapped layers per token.
  for (int b = 0; b < 2; ++b) {
    Cancel(cancelled);
    const std::string p =
        "transformer.text_fusion.layerwise_blocks." + std::to_string(b);
    const auto n1 = rt.ZeroRmsNorm(h, p + ".norm1", 1e-5F);
    const auto q = rt.ZeroRmsNorm(
                         rt.Linear(n1, p + ".attn.to_q")
                             .Reshape(h.rows * kTextHeads, 128),
                         p + ".attn.norm_q", 1e-5F)
                       .Reshape(h.rows, kTextDim);
    const auto k = rt.ZeroRmsNorm(
                         rt.Linear(n1, p + ".attn.to_k")
                             .Reshape(h.rows * kTextHeads, 128),
                         p + ".attn.norm_k", 1e-5F)
                       .Reshape(h.rows, kTextDim);
    const auto v = rt.Linear(n1, p + ".attn.to_v");
    const auto gate = rt.Linear(n1, p + ".attn.to_gate");
    const auto attn =
        rt.LayerwiseAttention(q, k, v, gate, encoded.tokens, kLayers, kTextHeads);
    h = rt.Add(h, rt.Linear(attn, p + ".attn.to_out.0"));
    const auto n2 = rt.ZeroRmsNorm(h, p + ".norm2", 1e-5F);
    h = rt.Add(h, rt.Linear(rt.GatedLinear(n2, p + ".ff.gate", p + ".ff.up"),
                            p + ".ff.down"));
  }
  rt.Observe(observer, "text_fusion.layerwise", h);

  // 2. Collapse layer axis [tokens * 12, 2560] -> [tokens, 2560].
  h = rt.ProjectTextLayers(h, "transformer.text_fusion.projector",
                           encoded.tokens, kLayers);
  rt.Observe(observer, "text_fusion.projected", h);

  // 3. Two refiner blocks attending across the valid text tokens.
  for (int b = 0; b < 2; ++b) {
    Cancel(cancelled);
    const std::string p =
        "transformer.text_fusion.refiner_blocks." + std::to_string(b);
    const auto n1 = rt.ZeroRmsNorm(h, p + ".norm1", 1e-5F);
    const auto q = rt.ZeroRmsNorm(
                         rt.Linear(n1, p + ".attn.to_q")
                             .Reshape(h.rows * kTextHeads, 128),
                         p + ".attn.norm_q", 1e-5F)
                       .Reshape(h.rows, kTextDim);
    const auto k = rt.ZeroRmsNorm(
                         rt.Linear(n1, p + ".attn.to_k")
                             .Reshape(h.rows * kTextHeads, 128),
                         p + ".attn.norm_k", 1e-5F)
                       .Reshape(h.rows, kTextDim);
    const auto v = rt.Linear(n1, p + ".attn.to_v");
    const auto gate = rt.Linear(n1, p + ".attn.to_gate");
    const auto attn =
        rt.Attention(q, k, v, kTextHeads, kTextHeads, 128, {}, &gate);
    h = rt.Add(h, rt.Linear(attn, p + ".attn.to_out.0"));
    const auto n2 = rt.ZeroRmsNorm(h, p + ".norm2", 1e-5F);
    h = rt.Add(h, rt.Linear(rt.GatedLinear(n2, p + ".ff.gate", p + ".ff.up"),
                            p + ".ff.down"));
  }
  rt.Observe(observer, "text_fusion.refined", h);

  // 4. Krea2TextProjection (`txt_in`: RMSNorm -> linear_1 -> GELU(tanh) -> linear_2).
  auto txt = rt.ZeroRmsNorm(h, "transformer.txt_in.norm", 1e-5F);
  txt = rt.Activate(rt.Linear(txt, "transformer.txt_in.linear_1"),
                    Activation::kGeluTanh);
  txt = rt.Linear(txt, "transformer.txt_in.linear_2");
  rt.Observe(observer, "text_fusion.txt_in", txt);
  return txt;
}

struct Coord3 {
  int t{0};
  int y{0};
  int x{0};
};

Image PrepareEditRefForVae(const Image& raw) {
  constexpr std::uint64_t kMaxRefPixels = 1024ULL * 1024ULL;
  int w = raw.width;
  int h = raw.height;
  const std::uint64_t pixels = static_cast<std::uint64_t>(w) * h;
  if (pixels > kMaxRefPixels) {
    const double scale =
        std::sqrt(static_cast<double>(kMaxRefPixels) / pixels);
    w = std::max(16, static_cast<int>(std::floor(w * scale)));
    h = std::max(16, static_cast<int>(std::floor(h * scale)));
  }
  w = std::max(16, (w / 16) * 16);
  h = std::max(16, (h / 16) * 16);
  if (w == raw.width && h == raw.height)
    return raw;
  return ResizeImage(raw, w, h);
}

// Build 3-axis Flux-style RoPE table [text_len + grid_h*grid_w + ref_len, 128]
// (cos, sin pairs) with axes_dims_rope=[32, 48, 48], rope_theta=1000.0 in
// FP64 -> FP32. Reference image r uses coordinate (1 + r, y, x).
Matrix BuildDitRope(Runtime& rt, int text_len, int grid_h, int grid_w,
                    std::span<const Coord3> ref_coords = {}) {
  const int img_len = grid_h * grid_w;
  const int ref_len = static_cast<int>(ref_coords.size());
  const int total_rows = text_len + img_len + ref_len;
  std::vector<float> rope(static_cast<std::size_t>(total_rows) * 128);

  // Precompute inverse frequencies in FP64 matching FluxPosEmbed.
  std::array<double, 16> inv_freq_t{};
  for (int p = 0; p < 16; ++p)
    inv_freq_t[p] = 1.0 / std::pow(1000.0, static_cast<double>(p) / 16.0);
  std::array<double, 24> inv_freq_hw{};
  for (int p = 0; p < 24; ++p)
    inv_freq_hw[p] = 1.0 / std::pow(1000.0, static_cast<double>(p) / 24.0);

  for (int row = 0; row < total_rows; ++row) {
    float* dst = rope.data() + static_cast<std::size_t>(row) * 128;
    double t = 0.0;
    double y = 0.0;
    double x = 0.0;
    if (row >= text_len && row < text_len + img_len) {
      const int idx = row - text_len;
      y = static_cast<double>(idx / grid_w);
      x = static_cast<double>(idx % grid_w);
    } else if (row >= text_len + img_len) {
      const auto& c = ref_coords[static_cast<std::size_t>(row - text_len - img_len)];
      t = static_cast<double>(c.t);
      y = static_cast<double>(c.y);
      x = static_cast<double>(c.x);
    }

    // Axis 0 (dims 0..31 -> pairs 0..15): t
    for (int p = 0; p < 16; ++p) {
      const double angle = t * inv_freq_t[p];
      dst[p * 2] = static_cast<float>(std::cos(angle));
      dst[p * 2 + 1] = static_cast<float>(std::sin(angle));
    }
    // Axis 1 (dims 32..79 -> pairs 16..39): y
    for (int p = 0; p < 24; ++p) {
      const double angle = y * inv_freq_hw[p];
      dst[(16 + p) * 2] = static_cast<float>(std::cos(angle));
      dst[(16 + p) * 2 + 1] = static_cast<float>(std::sin(angle));
    }
    // Axis 2 (dims 80..127 -> pairs 40..63): x
    for (int p = 0; p < 24; ++p) {
      const double angle = x * inv_freq_hw[p];
      dst[(40 + p) * 2] = static_cast<float>(std::cos(angle));
      dst[(40 + p) * 2 + 1] = static_cast<float>(std::sin(angle));
    }
  }
  return rt.UploadFloat(rope, total_rows, 128);
}

// Krea2TimestepEmbedding: cos-first sinusoidal (t*1000, dim=256) -> MLP.
Matrix EmbedTimestep(Runtime& rt, float sigma) {
  constexpr int kHalf = 128;
  const float t_bf16 = Bf16Round(sigma);
  const float scaled = t_bf16 * 1000.0F;
  std::vector<float> emb(256);
  const float log_1e4 = std::log(10000.0F);
  for (int i = 0; i < kHalf; ++i) {
    const float freq =
        std::exp(-log_1e4 * static_cast<float>(i) / static_cast<float>(kHalf));
    const float arg = scaled * freq;
    emb[i] = std::cos(arg);
    emb[kHalf + i] = std::sin(arg);
  }
  auto x = rt.Upload(emb, 1, 256);
  x = rt.Activate(rt.Linear(x, "transformer.time_embed.linear_1"),
                  Activation::kGeluTanh);
  return rt.Linear(x, "transformer.time_embed.linear_2");
}

struct DiffusionContext {
  Matrix text_features;  // Cached [text_len, 6144] after TextFusion + txt_in
  Matrix rope;           // Cached [text_len + img_len, 128] FP32
};

Matrix DenoiseStep(Runtime& rt, const Weights& weights,
                   const DiffusionContext& ctx, const Matrix& latents,
                   const Matrix* ref_latents, float sigma, int step,
                   const CancellationCheck& cancelled,
                   const Observer& observer) {
  const int text_len = ctx.text_features.rows;
  const int img_len = latents.rows;

  const auto temb = EmbedTimestep(rt, sigma);
  const auto temb_mod =
      rt.Linear(rt.Activate(temb, Activation::kGeluTanh),
                "transformer.time_mod_proj");

  const Matrix all_latents = (ref_latents && ref_latents->data)
                                 ? Concat(rt, {latents, *ref_latents})
                                 : latents;
  auto img_emb = rt.Linear(all_latents, "transformer.img_in");
  auto h = Concat(rt, {ctx.text_features, img_emb});
  if (step == 0)
    rt.Observe(observer, "dit.step0.input", h);

  const bool profile_step = (step == 1 && std::getenv("KREA2_PROFILE") != nullptr);
  double t_mod = 0, t_qkvg = 0, t_rope = 0, t_attn = 0, t_out = 0, t_ff1 = 0,
         t_ff2 = 0, t_res = 0;
  auto mark = [&]() {
    if (profile_step)
      rt.Synchronize();
    return Clock::now();
  };

  const int num_layers = weights.NumDitLayers();
  for (int b = 0; b < num_layers; ++b) {
    Cancel(cancelled);
    const std::string p =
        "transformer.transformer_blocks." + std::to_string(b);
    auto t0 = mark();
    const auto mod = rt.BlockModulation(temb_mod, p + ".scale_shift_table");
    const auto n1 = rt.ZeroRmsModulate(h, p + ".norm1", mod, 0, 1, 1e-5F);
    auto t1 = mark();
    const auto q_raw = rt.Linear(n1, p + ".attn.to_q");
    const auto k_raw = rt.Linear(n1, p + ".attn.to_k");
    const auto v = rt.Linear(n1, p + ".attn.to_v");
    const auto gate = rt.Linear(n1, p + ".attn.to_gate");
    auto t2 = mark();
    const bool head_major_qk = (h.rows >= 128);
    const auto q = rt.ZeroRmsRotary128(q_raw, p + ".attn.norm_q", 48, ctx.rope,
                                       1e-5F, head_major_qk);
    const auto k = rt.ZeroRmsRotary128(k_raw, p + ".attn.norm_k", 12, ctx.rope,
                                       1e-5F, head_major_qk);
    auto t3 = mark();
    const auto attn =
        rt.Attention(q, k, v, 48, 12, 128, {}, &gate, head_major_qk);
    auto t4 = mark();
    const auto attn_out = rt.Linear(attn, p + ".attn.to_out.0");
    auto t5 = mark();
    auto [h_after_attn, n2] = rt.GateResidualZeroRmsModulate(
        h, attn_out, p + ".norm2", mod, 2, 3, 4, 1e-5F);
    h = std::move(h_after_attn);
    auto t6 = mark();
    const auto ff_mid = rt.GatedLinear(n2, p + ".ff.gate", p + ".ff.up");
    auto t7 = mark();
    const auto ff_out = rt.Linear(ff_mid, p + ".ff.down");
    auto t8 = mark();
    h = rt.GateResidualAdd(h, ff_out, mod, 5);
    auto t9 = mark();
    if (profile_step) {
      auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      t_mod += ms(t0, t1);
      t_qkvg += ms(t1, t2);
      t_rope += ms(t2, t3);
      t_attn += ms(t3, t4);
      t_out += ms(t4, t5);
      t_res += ms(t5, t6) + ms(t8, t9);
      t_ff1 += ms(t6, t7);
      t_ff2 += ms(t7, t8);
    }

    if (step == 0 && (b == 0 || b == num_layers - 1))
      rt.Observe(observer, "dit.step0.block." + std::to_string(b), h);
  }
  if (profile_step) {
    const double sum = t_mod + t_qkvg + t_rope + t_attn + t_out + t_ff1 + t_ff2 + t_res;
    std::cout << "[PROFILE step1, 28 blocks] total=" << sum
              << " ms (x8=" << sum * 8 / 1000.0 << "s):"
              << " mod/norm1=" << t_mod
              << " qkvg=" << t_qkvg
              << " rope=" << t_rope
              << " attn=" << t_attn
              << " to_out=" << t_out
              << " ff_gate_up=" << t_ff1
              << " ff_down=" << t_ff2
              << " res/norm2=" << t_res << "\n";
  }

  // Final layer (only on image tokens!)
  const auto img_h = h.Slice(text_len, img_len);
  const auto final_mod =
      rt.FinalModulation(temb, "transformer.final_layer.scale_shift_table");
  const auto final_norm = rt.ZeroRmsModulate(
      img_h, "transformer.final_layer.norm", final_mod, 0, 1, 1e-5F);
  auto velocity = rt.Linear(final_norm, "transformer.final_layer.linear");
  if (step == 0)
    rt.Observe(observer, "dit.step0.velocity", velocity);
  return velocity;
}

// ============================================================================
// AutoencoderKLQwenImage (16-channel RGB VAE)
// ============================================================================

std::array<float, 16> VaeConstants(const Weights& weights, const char* key) {
  std::array<float, 16> values{};
  const auto& items = weights.VaeConfig().find(key)->items();
  for (int i = 0; i < 16; ++i)
    values[i] = static_cast<float>(items[i].as_double());
  return values;
}

Matrix VaeResidual(Runtime& rt, const Matrix& x, int height, int width,
                   const std::string& name, const Weights& weights) {
  Matrix shortcut = x;
  if (weights.Contains(name + ".conv_shortcut.weight"))
    shortcut = rt.Conv(x, height, width, name + ".conv_shortcut", 1, 0);
  auto h = rt.Conv(rt.Normalize(x, Norm::kVae, name + ".norm1", 1e-6F, true),
                   height, width, name + ".conv1");
  h = rt.Conv(rt.Normalize(h, Norm::kVae, name + ".norm2", 1e-6F, true), height,
              width, name + ".conv2");
  return rt.Add(h, shortcut);
}

Matrix VaeMid(Runtime& rt, const Matrix& x, int height, int width,
              const std::string& p, const Weights& weights) {
  auto h = VaeResidual(rt, x, height, width, p + ".resnets.0", weights);
  const int channels = h.cols;
  auto qkv = rt.Conv(rt.Normalize(h, Norm::kVae, p + ".attentions.0.norm"),
                     height, width, p + ".attentions.0.to_qkv", 1, 0);
  auto attention = rt.Attention(
      rt.Columns(qkv, 0, channels), rt.Columns(qkv, channels, channels),
      rt.Columns(qkv, channels * 2, channels), 1, 1, channels);
  h = rt.Add(h,
             rt.Conv(attention, height, width, p + ".attentions.0.proj", 1, 0));
  return VaeResidual(rt, h, height, width, p + ".resnets.1", weights);
}

Matrix EncodeVae(Runtime& rt, const Weights& weights, const Image& image,
                 const CancellationCheck& cancelled, const Observer& observer) {
  const int pixels_count = image.height * image.width;
  std::vector<float> rgb(static_cast<std::size_t>(pixels_count) * 3);
  for (int i = 0; i < pixels_count; ++i) {
    const int alpha = image.rgba[i * 4 + 3];
    for (int c = 0; c < 3; ++c) {
      const int prod = image.rgba[i * 4 + c] * alpha + 255 * (255 - alpha) + 128;
      const int val = (prod + (prod >> 8)) >> 8;
      rgb[static_cast<std::size_t>(i) * 3 + c] =
          static_cast<float>(val) / 255.0F * 2.0F - 1.0F;
    }
  }
  int height = image.height, width = image.width;
  auto x = rt.Conv(rt.Upload(rgb, pixels_count, 3), height, width,
                   "vae.encoder.conv_in");
  for (int idx = 0; idx <= 10; ++idx) {
    Cancel(cancelled);
    const std::string p = "vae.encoder.down_blocks." + std::to_string(idx);
    if (idx == 2 || idx == 5 || idx == 8) {
      x = rt.Conv(x, height, width, p + ".resample.1", 2, -1);
      height /= 2;
      width /= 2;
    } else {
      x = VaeResidual(rt, x, height, width, p, weights);
    }
  }
  x = VaeMid(rt, x, height, width, "vae.encoder.mid_block", weights);
  x = rt.Conv(rt.Normalize(x, Norm::kVae, "vae.encoder.norm_out", 1e-6F, true),
              height, width, "vae.encoder.conv_out");
  x = rt.Conv(x, height, width, "vae.quant_conv", 1, 0);
  x = rt.Columns(x, 0, 16);  // mu
  const auto mean = VaeConstants(weights, "latents_mean");
  const auto stddev = VaeConstants(weights, "latents_std");
  x = rt.ScaleAndPackLatents(x, height / 2, width / 2, mean, stddev);
  rt.Observe(observer, "vae.encoded", x);
  return x;
}

Image DecodeVae(Runtime& rt, const Weights& weights, const Matrix& packed,
                int grid_h, int grid_w, const CancellationCheck& cancelled,
                const Observer& observer) {
  const auto mean = VaeConstants(weights, "latents_mean");
  const auto stddev = VaeConstants(weights, "latents_std");
  int height = grid_h * 2, width = grid_w * 2;
  auto x = rt.UnpackAndScaleLatents(packed, grid_h, grid_w, mean, stddev);
  x = rt.Conv(x, height, width, "vae.post_quant_conv", 1, 0);
  x = rt.Conv(x, height, width, "vae.decoder.conv_in");
  x = VaeMid(rt, x, height, width, "vae.decoder.mid_block", weights);
  rt.Observe(observer, "vae.decoder.mid", x);

  for (int block = 0; block < 4; ++block) {
    Cancel(cancelled);
    const std::string p = "vae.decoder.up_blocks." + std::to_string(block);
    for (int r = 0; r < 3; ++r)
      x = VaeResidual(rt, x, height, width, p + ".resnets." + std::to_string(r),
                      weights);
    if (block < 3) {
      x = rt.Conv(x, height, width, p + ".upsamplers.0.resample.1", 1, 1, 2);
      height *= 2;
      width *= 2;
    }
    rt.Observe(observer, "vae.decoder.block." + std::to_string(block), x);
  }
  x = rt.Conv(rt.Normalize(x, Norm::kVae, "vae.decoder.norm_out", 1e-6F, true),
              height, width, "vae.decoder.conv_out");
  rt.Observe(observer, "vae.decoded", x);
  if (x.cols != 3)
    throw std::runtime_error("expected RGB VAE output");

  const auto pixels = rt.Download(x);
  const std::size_t num_pixels = static_cast<std::size_t>(width) * height;
  Image image{width, height, std::vector<std::uint8_t>(num_pixels * 4)};
  for (std::size_t i = 0; i < num_pixels; ++i) {
    for (int c = 0; c < 3; ++c) {
      const float raw = pixels[i * 3 + c];
      if (!std::isfinite(raw))
        throw std::runtime_error("nonfinite Krea 2 image output");
      const float v =
          std::clamp(raw * 0.5F + 0.5F, 0.0F, 1.0F);
      image.rgba[i * 4 + c] =
          static_cast<std::uint8_t>(std::nearbyint(v * 255.0F));
    }
    image.rgba[i * 4 + 3] = 255;
  }
  return image;
}

}  // namespace

struct Model::Impl {
  Weights weights;
  Tokenizer tokenizer;
  Runtime runtime;
  std::mutex mutex;
  std::mutex active_mutex;
  std::map<std::string, LoraAdapter, std::less<>> loras;
  std::optional<std::vector<Lora>> installed;
  std::vector<Lora> active;
  std::atomic<bool> lost{false};

  Impl(const std::filesystem::path& root, ModelOptions options)
      : weights(root, options.transformer_override),
        tokenizer(root),
        runtime(weights, options.quant) {}

  double SelectLoras(const std::vector<Lora>& requested,
                     const CancellationCheck& cancelled) {
    std::vector<Lora> selected;
    for (const auto& lora : requested)
      if (lora.scale != 0)
        selected.push_back(lora);
    if (installed == selected)
      return 0;
    const auto start = Clock::now();
    std::map<std::string, std::vector<LoraTerm>, std::less<>> terms;
    for (const auto& lora : selected) {
      const auto it = loras.find(lora.name);
      if (it == loras.end())
        throw std::invalid_argument("unknown LoRA adapter " + lora.name);
      for (const auto& patch : it->second.patches())
        terms[patch.target].push_back({&patch, lora.scale});
    }
    {
      std::lock_guard active_lock(active_mutex);
      active.clear();
    }
    installed.reset();
    try {
      const auto rebuild = runtime.SetLoras(std::move(terms));
      if (!rebuild.empty()) {
        Cancel(cancelled);
        runtime.UploadMissing("transformer.");
      }
      for (const auto& name : rebuild) {
        Cancel(cancelled);
        runtime.Weight(name);
      }
      runtime.Synchronize();
    } catch (...) {
      (void)hipStreamSynchronize(runtime.stream());
      throw;
    }
    installed = selected;
    std::lock_guard active_lock(active_mutex);
    active = std::move(selected);
    return Milliseconds(start);
  }
};

Model::Model(const std::filesystem::path& root, ModelOptions options)
    : impl_(std::make_unique<Impl>(root, options)) {}
Model::~Model() = default;

const SamplingConfig& Model::sampling() const {
  return impl_->weights.Sampling();
}

std::vector<std::uint32_t> Model::Tokenize(std::string_view text) const {
  return impl_->tokenizer.Encode(text);
}

LoraInfo Model::AddLora(const std::string& name,
                        const std::filesystem::path& path) {
  std::lock_guard lock(impl_->mutex);
  if (impl_->loras.contains(name))
    throw std::invalid_argument("duplicate LoRA adapter " + name);
  const auto& weights = impl_->weights;
  LoraAdapter adapter(path, [&](std::string_view tensor) {
    return weights.Contains(tensor) ? weights.Get(tensor).shape
                                    : std::vector<int>{};
  });
  LoraInfo info{adapter.format(), adapter.patches().size(), adapter.min_rank(),
                adapter.max_rank()};
  impl_->loras.emplace(name, std::move(adapter));
  return info;
}

std::vector<Lora> Model::ActiveLoras() const {
  std::lock_guard lock(impl_->active_mutex);
  return impl_->active;
}

Result Model::Generate(const Request& request,
                       const CancellationCheck& cancelled,
                       const Observer& observer,
                       std::span<const float> external_noise) {
  ValidateRequest(request);
  const int steps = sampling().ResolveSteps(request.steps);
  std::unique_lock lock(impl_->mutex);
  if (DeviceLost())
    throw std::runtime_error("Krea 2 GPU context lost; restart the server");
  Cancel(cancelled);
  const auto total_start = Clock::now();
  const double lora_ms = impl_->SelectLoras(request.loras, cancelled);
  const auto start = Clock::now();
  auto& rt = impl_->runtime;
  Result result;
  result.metrics.lora_ms = lora_ms;

  try {
    const int grid_h = request.height / 16;
    const int grid_w = request.width / 16;
    const int img_tokens = grid_h * grid_w;
    const float guidance =
        ResolveGuidance(request, sampling().is_distilled);
    const bool guided = guidance > 1.0F;
    const auto negative_observer = Prefixed(observer, "negative.");

    // 1. Encode prompt (+ negative prompt if CFG enabled)
    const auto encoded = EncodePrompt(rt, impl_->weights, impl_->tokenizer,
                                      request.prompt, cancelled, observer);
    std::optional<EncodedPrompt> neg_encoded;
    if (guided) {
      neg_encoded = EncodePrompt(rt, impl_->weights, impl_->tokenizer,
                                 request.negative_prompt, cancelled,
                                 negative_observer);
    }

    // 2. Encode reference images for edit conditioning (if any).
    std::vector<Image> prepped_refs;
    Matrix ref_latents;
    std::vector<Coord3> ref_coords;
    if (!request.images.empty()) {
      std::vector<Matrix> ref_mats;
      prepped_refs.reserve(request.images.size());
      ref_mats.reserve(request.images.size());
      for (std::size_t r = 0; r < request.images.size(); ++r) {
        auto prepped = PrepareEditRefForVae(request.images[r]);
        const int rh = prepped.height / 16;
        const int rw = prepped.width / 16;
        ref_mats.push_back(EncodeVae(rt, impl_->weights, prepped, cancelled,
                                     Prefixed(observer,
                                              "ref." + std::to_string(r) + ".")));
        for (int y = 0; y < rh; ++y)
          for (int x = 0; x < rw; ++x)
            ref_coords.push_back({1 + static_cast<int>(r), y, x});
        prepped_refs.push_back(std::move(prepped));
      }
      ref_latents = rt.Concat(ref_mats);
    }

    // 3. Run Krea2TextFusion + Krea2TextProjection ONCE per prompt (cached!).
    DiffusionContext ctx;
    ctx.text_features = FuseAndProjectText(rt, encoded, cancelled, observer);
    ctx.rope = BuildDitRope(rt, ctx.text_features.rows, grid_h, grid_w,
                            ref_coords);

    std::optional<DiffusionContext> neg_ctx;
    if (guided) {
      DiffusionContext nctx;
      nctx.text_features =
          FuseAndProjectText(rt, *neg_encoded, cancelled, negative_observer);
      nctx.rope = BuildDitRope(rt, nctx.text_features.rows, grid_h, grid_w,
                               ref_coords);
      neg_ctx = std::move(nctx);
      neg_encoded.reset();
    }

    // 4. Optional img2img VAE encoding
    const bool img2img = request.init_image && request.strength < 1.0;
    std::optional<Image> init_image;
    Matrix init_latent;
    if (img2img) {
      init_image =
          ResizeImage(*request.init_image, request.width, request.height);
      init_latent = EncodeVae(rt, impl_->weights, *init_image, cancelled,
                              Prefixed(observer, "init."));
    }
    rt.Synchronize();
    result.metrics.prompt_ms = Milliseconds(start);

    // 5. Prepare initial noise
    Matrix latent;
    const std::size_t latent_elems = static_cast<std::size_t>(img_tokens) * 64;
    if (!external_noise.empty()) {
      if (external_noise.size() != latent_elems)
        throw std::invalid_argument("external_noise size mismatch");
      latent = rt.Upload(external_noise, img_tokens, 64);
    } else {
      std::mt19937_64 rng(InitialNoiseSeed(
          request.seed, init_image ? &*init_image : nullptr, prepped_refs));
      std::normal_distribution<float> normal(0.0F, 1.0F);
      std::vector<float> noise(latent_elems);
      for (float& value : noise)
        value = normal(rng);
      latent = rt.Upload(noise, img_tokens, 64);
    }
    rt.Observe(observer, "noise", latent);

    // 6. Denoising loop (FlowMatchEulerDiscreteScheduler)
    const auto denoise_start = Clock::now();
    const auto sigmas =
        sampling().DenoiseSigmas(steps, request.strength, img_tokens);
    if (observer.Wants("sigmas"))
      observer.write("sigmas", sigmas, 1, static_cast<int>(sigmas.size()));
    const int run_steps = static_cast<int>(sigmas.size()) - 1;
    if (img2img) {
      latent = rt.NoiseMix(latent, init_latent, sigmas[0]);
      rt.Observe(observer, "init.latent", latent);
    }

    const Matrix* step_ref = ref_latents.data ? &ref_latents : nullptr;
    for (int step = 0; step < run_steps; ++step) {
      auto velocity = DenoiseStep(rt, impl_->weights, ctx, latent, step_ref,
                                  sigmas[step], step, cancelled, observer);
      if (guided) {
        const auto neg_vel =
            DenoiseStep(rt, impl_->weights, *neg_ctx, latent, step_ref,
                        sigmas[step], step, cancelled, negative_observer);
        velocity = rt.Guidance(velocity, neg_vel, guidance);
      }
      latent = rt.Euler(latent, velocity, sigmas[step + 1] - sigmas[step]);
      rt.Observe(observer, "latent." + std::to_string(step), latent);
    }
    rt.Synchronize();
    result.metrics.denoise_ms = Milliseconds(denoise_start);

    // 6. VAE Decode
    const auto vae_start = Clock::now();
    result.image = DecodeVae(rt, impl_->weights, latent, grid_h, grid_w,
                             cancelled, observer);
    rt.Synchronize();
    result.metrics.vae_ms = Milliseconds(vae_start);
    result.metrics.total_ms = Milliseconds(total_start);
    result.metrics.resident_weight_bytes = rt.WeightBytes();
    result.metrics.steps = run_steps;
    result.metrics.guidance_scale = guidance;
    return result;
  } catch (const std::exception& error) {
    const auto status = hipStreamSynchronize(rt.stream());
    const std::string_view what = error.what();
    if (status != hipSuccess || what.starts_with("Krea 2 HIP") ||
        what.starts_with("Krea 2 hipBLAS"))
      impl_->lost.store(true, std::memory_order_release);
    throw;
  } catch (...) {
    (void)hipStreamSynchronize(rt.stream());
    throw;
  }
}

bool Model::DeviceLost() const {
  return impl_->lost.load(std::memory_order_acquire);
}

}  // namespace gufo::models::krea2
