
#pragma once

#include "Material.h"
#include "GPUMaterial.h"

inline GPUMaterial makeGPUMaterial(const Material& material)
{
    GPUMaterial gpu{};

    gpu.baseColorFactor = material.baseColorFactor;
    gpu.emissiveFactor = glm::vec4(material.emissiveFactor, 0.0f);

    gpu.metallicFactor = material.metallicFactor;
    gpu.roughnessFactor = material.roughnessFactor;
    gpu.normalScale = material.normalScale;
    gpu.occlusionStrength = material.occlusionStrength;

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
