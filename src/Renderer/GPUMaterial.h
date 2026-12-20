
#pragma once

#include <cstdint>
#include <limits>

#include <glm/vec4.hpp>

struct alignas(16) GPUMaterial
{
    glm::vec4 baseColorFactor{ 1.0f };
    glm::vec4 emissiveFactor{ 0.0f };

    float metallicFactor = 1.0f;
    float roughnessFactor = 1.0f;
    float normalScale = 1.0f;
    float occlusionStrength = 1.0f;

    uint32_t baseColorTexture = UINT32_MAX;
    uint32_t normalTexture = UINT32_MAX;
    uint32_t metallicRoughnessTexture = UINT32_MAX;
    uint32_t occlusionTexture = UINT32_MAX;
    uint32_t emissiveTexture = UINT32_MAX;

    uint32_t padding[3]{};
};

static_assert(sizeof(GPUMaterial) == 80);
