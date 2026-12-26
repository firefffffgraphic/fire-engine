
#pragma once

#include "Material.h"
#include "GPUMaterial.h"

#include <cstdint>
#include <cstring>

inline uint16_t floatToHalf(float value)
{
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));

    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mantissa = bits & 0x7FFFFFu;

    // Infinity and NaN.
    if (exponent >= 31)
    {
        if ((bits & 0x7FFFFFFFu) > 0x7F800000u)
            return static_cast<uint16_t>(sign | 0x7E00u);

        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    // Underflow: zero or subnormal.
    if (exponent <= 0)
    {
        if (exponent < -10)
            return static_cast<uint16_t>(sign);

        mantissa |= 0x800000u;

        const uint32_t shift = static_cast<uint32_t>(14 - exponent);
        uint32_t result = mantissa >> shift;

        // Round to nearest, ties to even.
        const uint32_t remainder = mantissa & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1u);

        if (remainder > halfway ||
            (remainder == halfway && (result & 1u)))
        {
            ++result;
        }

        return static_cast<uint16_t>(sign | result);
    }

    // Normal number.
    uint32_t result =
        sign |
        (static_cast<uint32_t>(exponent) << 10) |
        (mantissa >> 13);

    const uint32_t remainder = mantissa & 0x1FFFu;

    // Round to nearest, ties to even.
    if (remainder > 0x1000u ||
        (remainder == 0x1000u && (result & 1u)))
    {
        ++result;
    }

    return static_cast<uint16_t>(result);
}

inline uint32_t packHalf2(float x, float y)
{
    return static_cast<uint32_t>(floatToHalf(x)) |
        (static_cast<uint32_t>(floatToHalf(y)) << 16);
}

inline GPUMaterial makeGPUMaterial(const Material& material)
{
    GPUMaterial gpu{};

    gpu.baseColorFactor = material.baseColorFactor;
    gpu.emissiveFactor = glm::vec4(material.emissiveFactor, 0.0f);

    gpu.packedFactors[0] = packHalf2(
        material.metallicFactor,
        material.roughnessFactor
    );

    gpu.packedFactors[1] = packHalf2(
        material.normalScale,
        material.occlusionStrength
    );

    gpu.uvSets =
        (static_cast<uint32_t>(material.baseColorUV) << 0) |
        (static_cast<uint32_t>(material.normalUV) << 1) |
        (static_cast<uint32_t>(material.metallicRoughnessUV) << 2) |
        (static_cast<uint32_t>(material.occlusionUV) << 3) |
        (static_cast<uint32_t>(material.emissiveUV) << 4);

    if (material.baseColorTexture)
        gpu.baseColorTexture =
        material.baseColorTexture->getDescriptorIndex();

    if (material.normalTexture)
        gpu.normalTexture =
        material.normalTexture->getDescriptorIndex();

    if (material.metallicRoughnessTexture)
        gpu.metallicRoughnessTexture =
        material.metallicRoughnessTexture->getDescriptorIndex();

    if (material.occlusionTexture)
        gpu.occlusionTexture =
        material.occlusionTexture->getDescriptorIndex();

    if (material.emissiveTexture)
        gpu.emissiveTexture =
        material.emissiveTexture->getDescriptorIndex();

    return gpu;
}
