#ifndef GUFO_MODELS_KREA2_MODEL_HPP_
#define GUFO_MODELS_KREA2_MODEL_HPP_

#include <cstdint>
#include <filesystem>
#include <functional>
#include <gufo/ext/image.hpp>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::krea2 {

using Image = ext::ImageBuffer;
using Request = ext::ImageRequest;
using Metrics = ext::ImageMetrics;
using Result = ext::ImageResult;
using CancellationCheck = ext::CancellationCheck;
using Lora = ext::ImageLora;
using LoraInfo = ext::ImageLoraInfo;
using InsufficientMemory = ext::ImageResourceError;

enum class QuantMode : std::uint8_t {
  kBf16 = 0,
  kInt8 = 1,
};

struct ModelOptions {
  QuantMode quant{QuantMode::kBf16};
  std::filesystem::path transformer_override;
};

inline constexpr int kMaxReferenceImages = 3;

Image DecodeImage(std::span<const std::uint8_t> bytes);
std::vector<std::uint8_t> EncodePng(const Image& image);
Image ResizeImage(const Image& image, int width, int height);
std::uint64_t InitialNoiseSeed(std::uint64_t seed,
                               const Image* init_image = nullptr,
                               std::span<const Image> references = {});

/// Development observer; tensors are FP32 views of the actual BF16/FP32 tensors.
struct Observer {
  std::function<void(std::string_view, std::span<const float>, int, int)> write;
  std::function<bool(std::string_view)> include;
  bool Wants(std::string_view name) const {
    return write && (!include || include(name));
  }
};

void ValidateRequest(const Request& request);

/// Gufo universal CFG convention: scale <= 1.0 runs unguided (single pass),
/// scale > 1.0 computes `uncond + scale * (cond - uncond)` which equals
/// Krea 2's `cond + (scale - 1.0) * (cond - uncond)`.
/// Defaults: Turbo (is_distilled=true) -> 1.0 (unguided);
///           Raw   (is_distilled=false) -> 5.5 (equivalent to Diffusers 4.5).
float ResolveGuidance(const Request& request, bool is_distilled);

inline constexpr ext::ImageCapabilities kCapabilities{
    .edits = true,
    .transparent_background = false,
    .guidance = true,
    .image_to_image = true,
};

struct SamplingConfig {
  bool is_distilled{true};
  int base_image_seq_len{256};
  int max_image_seq_len{6400};
  double base_shift{0.5};
  double max_shift{1.15};
  int num_train_timesteps{1000};

  int DefaultSteps() const { return is_distilled ? 8 : 28; }
  int ResolveSteps(int requested) const;
  std::vector<float> Sigmas(int requested, int image_tokens) const;
  std::vector<float> DenoiseSigmas(int requested, double strength,
                                   int image_tokens) const;
};

std::vector<float> StrengthTail(std::vector<float> sigmas, double strength);

class Model {
public:
  explicit Model(const std::filesystem::path& root,
                 ModelOptions options = {});
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  /// One execution at a time. Optional `external_noise` (packed [H/16*W/16, 64]
  /// FP32) enables exact noise-matched parity verification against Diffusers.
  Result Generate(const Request& request,
                  const CancellationCheck& cancelled = {},
                  const Observer& observer = {},
                  std::span<const float> external_noise = {});

  std::vector<std::uint32_t> Tokenize(std::string_view text) const;
  const SamplingConfig& sampling() const;
  LoraInfo AddLora(const std::string& name, const std::filesystem::path& path);
  std::vector<Lora> ActiveLoras() const;
  bool DeviceLost() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::krea2

#endif
