
#include "DDSLoader.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace
{
    uint32_t readU32(const std::vector<uint8_t>& bytes, size_t offset)
    {
        if (offset > bytes.size() || bytes.size() - offset < 4)
            throw std::runtime_error("DDS header is truncated.");

        return static_cast<uint32_t>(bytes[offset]) |
            (static_cast<uint32_t>(bytes[offset + 1]) << 8) |
            (static_cast<uint32_t>(bytes[offset + 2]) << 16) |
            (static_cast<uint32_t>(bytes[offset + 3]) << 24);
    }

    VkDeviceSize compressedMipSize(
        uint32_t width,
        uint32_t height,
        uint32_t blockBytes)
    {
        const uint64_t blocksX =
            std::max<uint64_t>(1, (static_cast<uint64_t>(width) + 3) / 4);

        const uint64_t blocksY =
            std::max<uint64_t>(1, (static_cast<uint64_t>(height) + 3) / 4);

        if (blocksX > std::numeric_limits<VkDeviceSize>::max() / blocksY / blockBytes)
            throw std::overflow_error("DDS mip size overflow.");

        return static_cast<VkDeviceSize>(blocksX * blocksY * blockBytes);
    }
}

DDSImage loadDDS(const std::string& path)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);

    if (!file)
        throw std::runtime_error("Failed to open DDS file: " + path);

    const std::streamoff end = file.tellg();

    if (end < 148)
        throw std::runtime_error(
            "DDS file is too small to contain a DX10 header: " + path);

    if (static_cast<uint64_t>(end) > std::numeric_limits<size_t>::max())
        throw std::overflow_error("DDS file is too large for this process.");

    std::vector<uint8_t> bytes(static_cast<size_t>(end));

    file.seekg(0, std::ios::beg);

    if (!file.read(
        reinterpret_cast<char*>(bytes.data()),
        static_cast<std::streamsize>(bytes.size())))
    {
        throw std::runtime_error("Failed to read DDS file: " + path);
    }

    if (bytes[0] != 'D' || bytes[1] != 'D' ||
        bytes[2] != 'S' || bytes[3] != ' ')
    {
        throw std::runtime_error("Invalid DDS magic: " + path);
    }

    if (readU32(bytes, 4) != 124 || readU32(bytes, 76) != 32)
        throw std::runtime_error("Invalid DDS header size: " + path);

    if (readU32(bytes, 84) != 0x30315844)
        throw std::runtime_error("DDS must use a DX10 format header: " + path);

    const uint32_t height = readU32(bytes, 12);
    const uint32_t width = readU32(bytes, 16);
    uint32_t mipLevels = readU32(bytes, 28);

    const uint32_t dxgiFormat = readU32(bytes, 128);
    const uint32_t resourceDimension = readU32(bytes, 132);
    const uint32_t miscFlag = readU32(bytes, 136);
    const uint32_t arraySize = readU32(bytes, 140);

    if (width == 0 || height == 0)
        throw std::runtime_error("DDS dimensions cannot be zero: " + path);

    if (resourceDimension != 3)
        throw std::runtime_error("Only 2D DDS textures are supported: " + path);

    if (arraySize != 1 || (miscFlag & 0x4) != 0)
        throw std::runtime_error("DDS arrays and cubemaps are not supported: " + path);

    VkFormat format = VK_FORMAT_UNDEFINED;
    constexpr uint32_t blockBytes = 16;

    switch (dxgiFormat)
    {
    case 83:
        format = VK_FORMAT_BC5_UNORM_BLOCK;
        break;

    case 98:
        format = VK_FORMAT_BC7_UNORM_BLOCK;
        break;

    case 99:
        format = VK_FORMAT_BC7_SRGB_BLOCK;
        break;

    default:
        throw std::runtime_error(
            "Unsupported DDS DXGI format (expected BC5 or BC7): " + path);
    }

    if (mipLevels == 0)
        mipLevels = 1;

    uint32_t maxMipLevels = 1;

    for (uint32_t dimension = std::max(width, height);
        dimension > 1;
        dimension >>= 1)
    {
        ++maxMipLevels;
    }

    if (mipLevels > maxMipLevels)
        throw std::runtime_error("DDS mip count exceeds the dimensions: " + path);

    DDSImage result;
    result.width = width;
    result.height = height;
    result.mipLevels = mipLevels;
    result.format = format;

    result.pixels.assign(bytes.begin() + 148, bytes.end());

    uint32_t mipWidth = width;
    uint32_t mipHeight = height;

    VkDeviceSize offset = 0;

    result.mipOffsets.reserve(mipLevels);
    result.mipSizes.reserve(mipLevels);

    for (uint32_t mip = 0; mip < mipLevels; ++mip)
    {
        const VkDeviceSize size =
            compressedMipSize(mipWidth, mipHeight, blockBytes);

        if (offset > result.pixels.size() ||
            size > result.pixels.size() - offset)
        {
            throw std::runtime_error(
                "DDS pixel data is truncated at mip " +
                std::to_string(mip) + ": " + path);
        }

        result.mipOffsets.push_back(offset);
        result.mipSizes.push_back(size);

        offset += size;

        mipWidth = std::max(1u, mipWidth / 2);
        mipHeight = std::max(1u, mipHeight / 2);
    }

    if (offset != result.pixels.size())
    {
        std::ostringstream message;

        message
            << "DDS payload size mismatch: " << path << '\n'
            << "Dimensions: " << width << "x" << height << '\n'
            << "DXGI format: " << dxgiFormat << '\n'
            << "Mip levels: " << mipLevels << '\n'
            << "Expected payload: " << offset << " bytes\n"
            << "Actual payload:   " << result.pixels.size() << " bytes\n"
            << "Difference:       "
            << static_cast<int64_t>(result.pixels.size()) -
            static_cast<int64_t>(offset)
            << " bytes\n";

        throw std::runtime_error(message.str());
    }

    return result;
}
