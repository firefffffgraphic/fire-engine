
#include "ImageLoader.h"

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <limits>
#include <stdexcept>
#include <string>

ImageData ImageLoader::loadRGBA8(const std::string& filepath)
{
    int width = 0;
    int height = 0;
    int sourceChannels = 0;

    stbi_uc* decoded = stbi_load(
        filepath.c_str(),
        &width,
        &height,
        &sourceChannels,
        STBI_rgb_alpha
    );

    if (!decoded)
    {
        const char* reason = stbi_failure_reason();

        throw std::runtime_error(
            "Failed to load image: " + filepath +
            (reason ? "\nReason: " + std::string(reason) : "")
        );
    }

    if (width <= 0 || height <= 0)
    {
        stbi_image_free(decoded);
        throw std::runtime_error(
            "Image has invalid dimensions: " + filepath
        );
    }

    const uint64_t pixelCount =
        static_cast<uint64_t>(width) *
        static_cast<uint64_t>(height);

    if (pixelCount >
        std::numeric_limits<size_t>::max() / 4)
    {
        stbi_image_free(decoded);
        throw std::overflow_error(
            "Image is too large: " + filepath
        );
    }

    ImageData result;

    result.width = static_cast<uint32_t>(width);
    result.height = static_cast<uint32_t>(height);

    const size_t byteSize =
        static_cast<size_t>(pixelCount) * 4;

    result.pixels.assign(decoded, decoded + byteSize);

    stbi_image_free(decoded);

    return result;
}
