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
    VkFormat format = VK_FORMAT_UNDEFINED;
    std::vector<uint8_t> pixels;
    std::vector<VkDeviceSize> mipOffsets;
    std::vector<VkDeviceSize> mipSizes;
};

// Loads single-layer, 2D DX10 DDS files containing BC5 UNORM or BC7 UNORM/SRGB.
DDSImage loadDDS(const std::string& path);
