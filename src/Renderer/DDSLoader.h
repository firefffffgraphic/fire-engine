#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>
#include <vector>

struct DDSImage
{
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mipLevels = 0;

    // 1 for 2D textures, 6 for cubemaps.
    uint32_t arrayLayers = 1;

    bool isCubemap = false;

    VkFormat format = VK_FORMAT_UNDEFINED;

    std::vector<uint8_t> pixels;

    // 2D: one entry per mip.
    // Cubemap: face-major, six entries per mip level.
    std::vector<VkDeviceSize> mipOffsets;
    std::vector<VkDeviceSize> mipSizes;
};

// Loads DX10 DDS textures.
//
// Supported formats:
//   BC5 UNORM
//   BC7 UNORM / SRGB
//   RGBA16F
//   RG16F
//
// Supports 2D textures and six-face cubemaps.
// Texture arrays and volume textures are not supported.
DDSImage loadDDS(const std::string& path);