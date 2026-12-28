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
    constexpr uint32_t DDS_HEADER_SIZE = 124;
    constexpr uint32_t DDS_PIXEL_FORMAT_SIZE = 32;
    constexpr uint32_t DDS_DX10_MAGIC = 0x30315844;

    constexpr uint32_t DDS_RESOURCE_DIMENSION_TEXTURE2D = 3;
    constexpr uint32_t DDS_RESOURCE_MISC_TEXTURECUBE = 0x4;

    constexpr uint32_t DXGI_FORMAT_R16G16_FLOAT = 34;
    constexpr uint32_t DXGI_FORMAT_BC5_UNORM = 83;
    constexpr uint32_t DXGI_FORMAT_R16G16B16A16_FLOAT = 10;
    constexpr uint32_t DXGI_FORMAT_BC7_UNORM = 98;
    constexpr uint32_t DXGI_FORMAT_BC7_UNORM_SRGB = 99;

    constexpr uint32_t DDSCAPS2_CUBEMAP = 0x200;
    constexpr uint32_t DDSCAPS2_CUBEMAP_ALL_FACES = 0xFC00;

    uint32_t readU32(
        const std::vector<uint8_t>& bytes,
        size_t offset
    )
    {
        if (offset > bytes.size() ||
            bytes.size() - offset < 4)
        {
            throw std::runtime_error(
                "DDS header is truncated."
            );
        }

        return static_cast<uint32_t>(bytes[offset]) |
            (static_cast<uint32_t>(bytes[offset + 1]) << 8) |
            (static_cast<uint32_t>(bytes[offset + 2]) << 16) |
            (static_cast<uint32_t>(bytes[offset + 3]) << 24);
    }

    VkDeviceSize checkedMultiply(
        VkDeviceSize a,
        VkDeviceSize b
    )
    {
        if (b != 0 &&
            a > std::numeric_limits<VkDeviceSize>::max() / b)
        {
            throw std::overflow_error(
                "DDS mip size overflow."
            );
        }

        return a * b;
    }

    VkDeviceSize compressedMipSize(
        uint32_t width,
        uint32_t height,
        uint32_t blockBytes
    )
    {
        const VkDeviceSize blocksX =
            std::max<VkDeviceSize>(
                1,
                (static_cast<VkDeviceSize>(width) + 3) / 4
            );

        const VkDeviceSize blocksY =
            std::max<VkDeviceSize>(
                1,
                (static_cast<VkDeviceSize>(height) + 3) / 4
            );

        return checkedMultiply(
            checkedMultiply(blocksX, blocksY),
            blockBytes
        );
    }

    VkDeviceSize uncompressedMipSize(
        uint32_t width,
        uint32_t height,
        uint32_t bytesPerPixel
    )
    {
        const VkDeviceSize pixels = checkedMultiply(
            static_cast<VkDeviceSize>(width),
            static_cast<VkDeviceSize>(height)
        );

        return checkedMultiply(
            pixels,
            bytesPerPixel
        );
    }

    uint32_t calculateMaxMipLevels(
        uint32_t width,
        uint32_t height
    )
    {
        uint32_t levels = 1;

        for (uint32_t dimension = std::max(width, height);
            dimension > 1;
            dimension >>= 1)
        {
            ++levels;
        }

        return levels;
    }

    struct FormatInfo
    {
        VkFormat format = VK_FORMAT_UNDEFINED;
        uint32_t blockBytes = 0;
        uint32_t bytesPerPixel = 0;
        bool compressed = false;
    };

    FormatInfo getFormatInfo(uint32_t dxgiFormat)
    {
        switch (dxgiFormat)
        {
        case DXGI_FORMAT_R16G16_FLOAT:
            return {
                VK_FORMAT_R16G16_SFLOAT,
                0,
                4,
                false
            };

        case DXGI_FORMAT_R16G16B16A16_FLOAT:
            return {
                VK_FORMAT_R16G16B16A16_SFLOAT,
                0,
                8,
                false
            };

        case DXGI_FORMAT_BC5_UNORM:
            return {
                VK_FORMAT_BC5_UNORM_BLOCK,
                16,
                0,
                true
            };

        case DXGI_FORMAT_BC7_UNORM:
            return {
                VK_FORMAT_BC7_UNORM_BLOCK,
                16,
                0,
                true
            };

        case DXGI_FORMAT_BC7_UNORM_SRGB:
            return {
                VK_FORMAT_BC7_SRGB_BLOCK,
                16,
                0,
                true
            };

        default:
            throw std::runtime_error(
                "Unsupported DDS DXGI format: " +
                std::to_string(dxgiFormat)
            );
        }
    }

    VkDeviceSize calculateMipSize(
        const FormatInfo& format,
        uint32_t width,
        uint32_t height
    )
    {
        if (format.compressed)
        {
            return compressedMipSize(
                width,
                height,
                format.blockBytes
            );
        }

        return uncompressedMipSize(
            width,
            height,
            format.bytesPerPixel
        );
    }
}

DDSImage loadDDS(const std::string& path)
{
    std::ifstream file(
        path,
        std::ios::binary | std::ios::ate
    );

    if (!file)
    {
        throw std::runtime_error(
            "Failed to open DDS file: " + path
        );
    }

    const std::streamoff end = file.tellg();

    if (end < 148)
    {
        throw std::runtime_error(
            "DDS file is too small to contain a DX10 header: " +
            path
        );
    }

    if (static_cast<uint64_t>(end) >
        std::numeric_limits<size_t>::max())
    {
        throw std::overflow_error(
            "DDS file is too large for this process."
        );
    }

    std::vector<uint8_t> bytes(
        static_cast<size_t>(end)
    );

    file.seekg(0, std::ios::beg);

    if (!file.read(
        reinterpret_cast<char*>(bytes.data()),
        static_cast<std::streamsize>(bytes.size())))
    {
        throw std::runtime_error(
            "Failed to read DDS file: " + path
        );
    }

    // --------------------------------------------------
    // Validate DDS header
    // --------------------------------------------------

    if (bytes[0] != 'D' ||
        bytes[1] != 'D' ||
        bytes[2] != 'S' ||
        bytes[3] != ' ')
    {
        throw std::runtime_error(
            "Invalid DDS magic: " + path
        );
    }

    if (readU32(bytes, 4) != DDS_HEADER_SIZE ||
        readU32(bytes, 76) != DDS_PIXEL_FORMAT_SIZE)
    {
        throw std::runtime_error(
            "Invalid DDS header size: " + path
        );
    }

    if (readU32(bytes, 84) != DDS_DX10_MAGIC)
    {
        throw std::runtime_error(
            "DDS must use a DX10 format header: " + path
        );
    }

    const uint32_t height = readU32(bytes, 12);
    const uint32_t width = readU32(bytes, 16);

    uint32_t mipLevels = readU32(bytes, 28);

    const uint32_t dxgiFormat = readU32(bytes, 128);
    const uint32_t resourceDimension = readU32(bytes, 132);
    const uint32_t miscFlag = readU32(bytes, 136);
    const uint32_t arraySize = readU32(bytes, 140);

    const uint32_t legacyCaps2 = readU32(bytes, 112);

    if (width == 0 || height == 0)
    {
        throw std::runtime_error(
            "DDS dimensions cannot be zero: " + path
        );
    }

    if (resourceDimension != DDS_RESOURCE_DIMENSION_TEXTURE2D)
    {
        throw std::runtime_error(
            "Only 2D DDS textures are supported: " + path
        );
    }

    if (arraySize != 1)
    {
        throw std::runtime_error(
            "DDS texture arrays are not supported: " + path
        );
    }

    const bool isCubemap =
        (miscFlag & DDS_RESOURCE_MISC_TEXTURECUBE) != 0;

    // --------------------------------------------------
    // Validate cubemap flags
    // --------------------------------------------------

    if (isCubemap)
    {
        if (width != height)
        {
            throw std::runtime_error(
                "DDS cubemap faces must be square: " + path
            );
        }

        if ((legacyCaps2 & DDSCAPS2_CUBEMAP) == 0 ||
            (legacyCaps2 & DDSCAPS2_CUBEMAP_ALL_FACES)
            != DDSCAPS2_CUBEMAP_ALL_FACES)
        {
            throw std::runtime_error(
                "DDS cubemap is missing required face flags: " +
                path
            );
        }
    }
    else if ((legacyCaps2 & DDSCAPS2_CUBEMAP) != 0)
    {
        throw std::runtime_error(
            "Legacy cubemap flags found without the DX10 "
            "cubemap flag: " + path
        );
    }

    // --------------------------------------------------
    // Determine GPU format
    // --------------------------------------------------

    const FormatInfo formatInfo = getFormatInfo(dxgiFormat);

    // Keep RG16F and RGBA16F for linear HDR data.
    // BC formats remain supported for existing assets.
    if (isCubemap &&
        formatInfo.format != VK_FORMAT_R16G16B16A16_SFLOAT)
    {
        throw std::runtime_error(
            "Only RGBA16F cubemaps are supported: " + path
        );
    }

    VkFormat format = formatInfo.format;

    // --------------------------------------------------
    // Validate mip count
    // --------------------------------------------------

    if (mipLevels == 0)
        mipLevels = 1;

    const uint32_t maxMipLevels =
        calculateMaxMipLevels(width, height);

    if (mipLevels > maxMipLevels)
    {
        throw std::runtime_error(
            "DDS mip count exceeds the dimensions: " + path
        );
    }

    // --------------------------------------------------
    // Initialize result
    // --------------------------------------------------

    DDSImage result;

    result.width = width;
    result.height = height;
    result.mipLevels = mipLevels;
    result.isCubemap = isCubemap;
    result.arrayLayers = isCubemap ? 6 : 1;
    result.format = format;

    result.pixels.assign(
        bytes.begin() + 148,
        bytes.end()
    );

    // --------------------------------------------------
    // Calculate mip offsets and sizes
    // --------------------------------------------------

    const uint32_t faceCount = result.arrayLayers;

    const size_t entryCount =
        static_cast<size_t>(faceCount) * mipLevels;

    result.mipOffsets.reserve(entryCount);
    result.mipSizes.reserve(entryCount);

    VkDeviceSize offset = 0;

    // DDS cubemap payload ordering:
    // all mips of face 0, then all mips of face 1, etc.
    for (uint32_t face = 0; face < faceCount; ++face)
    {
        uint32_t mipWidth = width;
        uint32_t mipHeight = height;

        for (uint32_t mip = 0; mip < mipLevels; ++mip)
        {
            const VkDeviceSize mipSize = calculateMipSize(
                formatInfo,
                mipWidth,
                mipHeight
            );

            if (offset > result.pixels.size() ||
                mipSize > result.pixels.size() - offset)
            {
                std::ostringstream message;

                message
                    << "DDS pixel data is truncated.\n"
                    << "File: " << path << '\n'
                    << "Face: " << face << '\n'
                    << "Mip: " << mip;

                throw std::runtime_error(message.str());
            }

            result.mipOffsets.push_back(offset);
            result.mipSizes.push_back(mipSize);

            offset += mipSize;

            mipWidth = std::max(1u, mipWidth / 2);
            mipHeight = std::max(1u, mipHeight / 2);
        }
    }

    // --------------------------------------------------
    // Validate complete payload
    // --------------------------------------------------

    if (offset != result.pixels.size())
    {
        std::ostringstream message;

        message
            << "DDS payload size mismatch: " << path << '\n'
            << "Dimensions: " << width << "x" << height << '\n'
            << "DXGI format: " << dxgiFormat << '\n'
            << "Mip levels: " << mipLevels << '\n'
            << "Faces: " << faceCount << '\n'
            << "Expected payload: " << offset << " bytes\n"
            << "Actual payload:   "
            << result.pixels.size() << " bytes\n"
            << "Difference:       "
            << static_cast<int64_t>(result.pixels.size()) -
            static_cast<int64_t>(offset)
            << " bytes\n";

        throw std::runtime_error(message.str());
    }

    return result;
}