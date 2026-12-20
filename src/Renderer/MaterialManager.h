
#pragma once

#include <cstdint>
#include <vector>

#include <vulkan/vulkan.h>

#include "Material.h"
#include "GPUMaterial.h"
#include "MaterialUtils.h"

#include "VulkanStaticBufferArena.h"
#include "VulkanUploadContext.h"

class MaterialManager
{
public:
    MaterialManager(
        VulkanStaticBufferArena& arena,
        VulkanUploadContext& uploadContext
    );
    void markUsed(uint64_t timelineValue);
    uint32_t addMaterial(Material material);

    uint64_t upload();

    const Material& getMaterial(uint32_t index) const;

    uint32_t getMaterialCount() const;

    bool isUploaded() const;

    VkBuffer getGPUBuffer() const;
    VkDeviceSize getGPUOffset() const;
    VkDeviceSize getGPUSize() const;

    VkDescriptorBufferInfo getDescriptorInfo() const;

private:
    VulkanStaticBufferArena& arena;
    VulkanUploadContext& uploadContext;

    std::vector<Material> materials;
    std::vector<GPUMaterial> gpuMaterials;

    VulkanStaticBufferArena::Allocation allocation{};

    bool uploaded = false;
    uint64_t uploadTimelineValue = 0;
};
