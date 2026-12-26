
#pragma once

#include <cstdint>
#include <memory>

#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include "VulkanTexture.h"

enum class AlphaMode : uint32_t
{
    Opaque,
    Mask,
    Blend
};

class Material
{
public:
    // PBR factors
    glm::vec4 baseColorFactor{ 1.0f };
    glm::vec3 emissiveFactor{ 0.0f };

    float metallicFactor = 1.0f;
    float roughnessFactor = 1.0f;

    float normalScale = 1.0f;
    float occlusionStrength = 1.0f;

    float alphaCutoff = 0.5f;
    AlphaMode alphaMode = AlphaMode::Opaque;

    bool doubleSided = false;

    bool baseColorUV = false;
    bool normalUV = false;
    bool metallicRoughnessUV = false;
    bool occlusionUV = false;
    bool emissiveUV = false;

    // PBR textures
    std::shared_ptr<VulkanTexture> baseColorTexture;
    std::shared_ptr<VulkanTexture> normalTexture;
    std::shared_ptr<VulkanTexture> metallicRoughnessTexture;
    std::shared_ptr<VulkanTexture> occlusionTexture;
    std::shared_ptr<VulkanTexture> emissiveTexture;

    
};
