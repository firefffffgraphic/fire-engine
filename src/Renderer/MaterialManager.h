
#pragma once

#include <cstdint>
#include <vector>

#include <vulkan/vulkan.h>

#include "Material.h"
#include "GPUMaterial.h"
#include "MaterialUtils.h"

#include "VulkanBufferPool.h"
#include "VulkanUploadContext.h"
#include "VulkanQueue.h"

class VulkanUploadQueue;

class MaterialManager
{
public:
    MaterialManager(
        VulkanBufferPool& bufferPool,
        VulkanUploadContext& uploadContext,
        VulkanQueue& queue,
        uint32_t maxMaterialCount = 16384
    );

    uint32_t addMaterial(Material material);

    void updateMaterial(
        uint32_t index,
        Material material
    );

    void onUploadsSubmitted(uint64_t timelineValue);
    bool hasQueuedUpload() const;

    // Initial GPU allocation and upload.
    void upload(VulkanUploadQueue& uploadQueue);

    // Explicitly uploads changes accumulated since the last upload.
    // Returns 0 when there is nothing to upload.
    void enqueuePendingUploads(VulkanUploadQueue& uploadQueue);

    void markUsed(uint64_t timelineValue);
    // Call only after VulkanUploadQueue::processUploads() succeeds.


    uint64_t revision = 0;
    uint64_t queuedRevision = 0;

    bool uploadQueued = false;

    const Material& getMaterial(uint32_t index) const;

    uint32_t getMaterialCount() const;
    uint32_t getMaxMaterialCount() const;

    bool isUploaded() const;
    bool hasPendingUploads() const;

    VkBuffer getGPUBuffer() const;
    VkDeviceSize getGPUOffset() const;
    VkDeviceSize getGPUSize() const;

    VkDescriptorBufferInfo getDescriptorInfo() const;

private:
    void rebuildGPUMaterials();
    void markDirty();

private:
    VulkanBufferPool& bufferPool;
    VulkanUploadContext& uploadContext;
    VulkanQueue& queue;


    uint32_t maxMaterialCount = 0;

    std::vector<Material> materials;
    std::vector<GPUMaterial> gpuMaterials;

    VulkanBufferPool::Allocation allocation{};

    bool uploaded = false;
    bool pendingUpload = false;

    uint64_t uploadTimelineValue = 0;
    uint64_t lastUseTimelineValue = 0;
};
