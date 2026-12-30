#include <algorithm>
#include <array>
#include <cmath>
#include <gufo/ext/image.hpp>
#include <gufo/ext/sha256.hpp>
#include <limits>
#include <numbers>
#include <stdexcept>

#include "model.hpp"

namespace gufo::models::krea2 {
namespace {

void CheckImage(const Image& image) {
  if (image.width <= 0 || image.height <= 0 ||
      static_cast<std::uint64_t>(image.width) * image.height >
          core::kMaxImagePixels ||
      image.rgba.size() !=
          static_cast<std::size_t>(image.width) * image.height * 4)
    throw std::invalid_argument("invalid RGBA image dimensions");
}

struct Filter {
  int begin{0};
  std::vector<std::int32_t> weights;
};

std::vector<Filter> LanczosFilters(int input, int output) {
  std::vector<Filter> result(output);
  const double scale = static_cast<double>(input) / output;
  const double filter_scale = std::max(scale, 1.0);
  const double support = filter_scale * 3;
  for (int dst = 0; dst < output; ++dst) {
    const double center = (dst + 0.5) * scale;
    const int start = std::max(0, static_cast<int>(center - support + 0.5));
    const int end = std::min(input, static_cast<int>(center + support + 0.5));
    auto& f = result[dst];
    f.begin = start;
    std::vector<double> values;
    double sum = 0;
    for (int i = start; i < end; ++i) {
      const double x = (i - center + 0.5) / filter_scale;
      const auto sinc = [](double z) {
        return z == 0 ? 1.0
                      : std::sin(z * std::numbers::pi) / (z * std::numbers::pi);
      };
      const double w = (x >= -3 && x < 3) ? sinc(x) * sinc(x / 3) : 0;
      values.push_back(w);
      sum += w;
    }
    for (double value : values)
      f.weights.push_back(static_cast<std::int32_t>(value / sum * (1 << 22) +
                                                    (value < 0 ? -0.5 : 0.5)));
  }
  return result;
}

}  // namespace

std::uint64_t InitialNoiseSeed(std::uint64_t seed, const Image* init_image,
                               std::span<const Image> references) {
  if (!init_image && references.empty())
    return seed;
  crypto::Sha256Hasher hash;
  const auto append = [&](std::uint64_t value) {
    std::array<std::uint8_t, 8> bytes{};
    for (int i = 0; i < 8; ++i)
      bytes[i] = static_cast<std::uint8_t>(value >> (8 * i));
    hash.Update(bytes);
  };
  if (references.empty()) {
    constexpr std::uint8_t domain[] = "Krea-2 img2img noise v1";
    hash.Update(domain);
    append(seed);
    CheckImage(*init_image);
    append(init_image->width);
    append(init_image->height);
    hash.Update(init_image->rgba);
  } else {
    constexpr std::uint8_t domain[] = "Krea-2 edit noise v1";
    hash.Update(domain);
    append(seed);
    append(references.size());
    for (const auto& ref : references) {
      CheckImage(ref);
      append(ref.width);
      append(ref.height);
      hash.Update(ref.rgba);
    }
    if (init_image) {
      append(1);
      CheckImage(*init_image);
      append(init_image->width);
      append(init_image->height);
      hash.Update(init_image->rgba);
    } else {
      append(0);
    }
  }
  const auto digest = hash.Finish();
  std::uint64_t result = 0;
  for (int i = 0; i < 8; ++i)
    result |= static_cast<std::uint64_t>(digest[i]) << (8 * i);
  return result;
}

Image DecodeImage(std::span<const std::uint8_t> bytes) {
  if (bytes.size() > core::kMaxEncodedImageBytes || bytes.size() < 8)
    throw std::invalid_argument("invalid or oversized input image");
  auto image = core::DecodeImageRgba(bytes);
  return {static_cast<int>(image.width), static_cast<int>(image.height),
          std::move(image.rgba)};
}

std::vector<std::uint8_t> EncodePng(const Image& image) {
  CheckImage(image);
  return core::EncodePngRgba(static_cast<std::uint32_t>(image.width),
                             static_cast<std::uint32_t>(image.height),
                             image.rgba);
}

Image ResizeImage(const Image& image, int width, int height) {
  CheckImage(image);
  if (width <= 0 || height <= 0 ||
      static_cast<std::uint64_t>(width) * height > core::kMaxImagePixels)
    throw std::invalid_argument("invalid resized image dimensions");
  if (width == image.width && height == image.height)
    return image;
  Image source = image;
  for (std::size_t i = 0; i < source.rgba.size(); i += 4)
    for (int c = 0; c < 3; ++c) {
      const int v = source.rgba[i + c] * source.rgba[i + 3] + 128;
      source.rgba[i + c] = static_cast<std::uint8_t>((v + (v >> 8)) >> 8);
    }
  const auto horizontal = LanczosFilters(image.width, width);
  const auto vertical = LanczosFilters(image.height, height);
  Image temp{width, image.height,
             std::vector<std::uint8_t>(static_cast<std::size_t>(width) *
                                       image.height * 4)};
  Image output{
      width, height,
      std::vector<std::uint8_t>(static_cast<std::size_t>(width) * height * 4)};
  for (int y = 0; y < image.height; ++y)
    for (int x = 0; x < width; ++x)
      for (int c = 0; c < 4; ++c) {
        std::int64_t sum = 1 << 21;
        const auto& f = horizontal[x];
        for (std::size_t k = 0; k < f.weights.size(); ++k)
          sum += static_cast<std::int64_t>(f.weights[k]) *
                 source.rgba[(static_cast<std::size_t>(y) * image.width +
                              f.begin + k) *
                                 4 +
                             c];
        temp.rgba[(static_cast<std::size_t>(y) * width + x) * 4 + c] =
            static_cast<std::uint8_t>(
                std::clamp<std::int64_t>(sum >> 22, 0, 255));
      }
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x)
      for (int c = 0; c < 4; ++c) {
        std::int64_t sum = 1 << 21;
        const auto& f = vertical[y];
        for (std::size_t k = 0; k < f.weights.size(); ++k)
          sum += static_cast<std::int64_t>(f.weights[k]) *
                 temp.rgba[((f.begin + k) * width + x) * 4 + c];
        output.rgba[(static_cast<std::size_t>(y) * width + x) * 4 + c] =
            static_cast<std::uint8_t>(
                std::clamp<std::int64_t>(sum >> 22, 0, 255));
      }
  for (std::size_t i = 0; i < output.rgba.size(); i += 4) {
    const int alpha = output.rgba[i + 3];
    if (alpha != 0 && alpha != 255)
      for (int c = 0; c < 3; ++c)
        output.rgba[i + c] = static_cast<std::uint8_t>(
            std::min(255, output.rgba[i + c] * 255 / alpha));
  }
  return output;
}

void ValidateRequest(const Request& request) {
  if (request.prompt.size() > (64U << 10U))
    throw std::invalid_argument("image prompt exceeds 64 KiB");
  if (request.width < 64 || request.height < 64 || request.width % 16 ||
      request.height % 16 || request.width > 4096 || request.height > 4096 ||
      static_cast<std::uint64_t>(request.width) * request.height > 4718592)
    throw std::invalid_argument(
        "Krea 2 image size must be multiples of 16, between 64 and 4096 per "
        "side, and at most 4.5 megapixels");
  if (request.steps != 0 && (request.steps < 1 || request.steps > 100))
    throw std::invalid_argument("Krea 2 steps must be between 1 and 100");
  if (request.images.size() > kMaxReferenceImages)
    throw std::invalid_argument("Krea 2 supports at most 3 reference images");
  for (const auto& image : request.images)
    CheckImage(image);
  if (request.loras.size() > 16)
    throw std::invalid_argument("image requests apply at most 16 LoRAs");
  for (std::size_t i = 0; i < request.loras.size(); ++i) {
    const auto& lora = request.loras[i];
    if (lora.name.empty())
      throw std::invalid_argument("LoRA name must not be empty");
    for (std::size_t j = 0; j < i; ++j)
      if (request.loras[j].name == lora.name)
        throw std::invalid_argument("duplicate LoRA " + lora.name);
    if (!std::isfinite(lora.scale) || std::abs(lora.scale) > 10)
      throw std::invalid_argument(
          "LoRA scale must be finite and at most 10 in magnitude");
  }
  if (request.negative_prompt.size() > (64U << 10U))
    throw std::invalid_argument("negative prompt exceeds 64 KiB");
  if (request.guidance_scale &&
      !(*request.guidance_scale >= 0 && *request.guidance_scale <= 100))
    throw std::invalid_argument("guidance_scale must be between 0 and 100");
  if (!(request.strength >= 0.01 && request.strength <= 1))
    throw std::invalid_argument("strength must be between 0.01 and 1");
  if (request.strength < 1 && !request.init_image)
    throw std::invalid_argument("strength below 1 requires an input image");
  if (request.init_image)
    CheckImage(*request.init_image);
}

float ResolveGuidance(const Request& request, bool is_distilled) {
  if (request.guidance_scale)
    return *request.guidance_scale;
  return is_distilled ? 1.0F : 5.5F;
}

std::vector<float> StrengthTail(std::vector<float> sigmas, double strength) {
  if (!(strength > 0 && strength <= 1))
    throw std::invalid_argument("invalid image denoise strength");
  const auto steps = static_cast<double>(sigmas.size() - 1);
  const auto start = static_cast<std::ptrdiff_t>(
      std::max(steps - std::min(steps * strength, steps), 0.0));
  sigmas.erase(sigmas.begin(), sigmas.begin() + start);
  return sigmas;
}

int SamplingConfig::ResolveSteps(int requested) const {
  const int steps = requested == 0 ? DefaultSteps() : requested;
  if (steps < 1 || steps > 100)
    throw std::invalid_argument("Krea 2 steps must be between 1 and 100");
  return steps;
}

std::vector<float> SamplingConfig::Sigmas(int requested,
                                          int image_tokens) const {
  const int steps = ResolveSteps(requested);
  double mu = 1.15;
  if (!is_distilled) {
    const double m = (max_shift - base_shift) /
                     static_cast<double>(max_image_seq_len - base_image_seq_len);
    const double b = base_shift - m * base_image_seq_len;
    mu = static_cast<double>(image_tokens) * m + b;
  }
  const double shift = std::exp(mu);
  std::vector<float> sigmas(steps + 1);
  for (int i = 0; i < steps; ++i) {
    // Diffusers: np.linspace(1.0, 1.0 / steps, steps)
    const double t =
        steps == 1 ? 1.0
                   : 1.0 - static_cast<double>(i) * (1.0 - 1.0 / steps) /
                               static_cast<double>(steps - 1);
    const double s =
        t >= 1.0 ? 1.0 : shift / (shift + (1.0 / t - 1.0));
    sigmas[i] = static_cast<float>(s);
  }
  sigmas[steps] = 0.0F;
  return sigmas;
}

std::vector<float> SamplingConfig::DenoiseSigmas(int requested, double strength,
                                                 int image_tokens) const {
  return StrengthTail(Sigmas(requested, image_tokens), strength);
}

}  // namespace gufo::models::krea2
