
#pragma once

#include <cstdint>
#include <limits>

#include <glm/vec4.hpp>

struct alignas(16) GPUMaterial
{
    glm::vec4 baseColorFactor{ 1.0f };
    glm::vec4 emissiveFactor{ 0.0f };

    // x: metallic, y: roughness
    // x: normalScale, y: occlusionStrength
    uint32_t packedFactors[2]{};

    uint32_t baseColorTexture = UINT32_MAX;
    uint32_t normalTexture = UINT32_MAX;
    uint32_t metallicRoughnessTexture = UINT32_MAX;
    uint32_t occlusionTexture = UINT32_MAX;
    uint32_t emissiveTexture = UINT32_MAX;

    uint32_t uvSets = 0;
};

static_assert(sizeof(GPUMaterial) == 64);
