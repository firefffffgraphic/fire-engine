
#include "MaterialManager.h"
#include "VulkanUploadQueue.h"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

MaterialManager::MaterialManager(
    VulkanBufferPool& bufferPool,
    VulkanUploadContext& uploadContext,
    VulkanQueue& queue,
    uint32_t maxMaterialCount
)
    : bufferPool(bufferPool),
    uploadContext(uploadContext),
    queue(queue),
    maxMaterialCount(maxMaterialCount)
{
    if (maxMaterialCount == 0)
    {
        throw std::invalid_argument(
            "MaterialManager capacity cannot be zero."
        );
    }

    const VkDeviceSize maxByteSize =
        std::numeric_limits<VkDeviceSize>::max();

    if (static_cast<VkDeviceSize>(maxMaterialCount) >
        maxByteSize / sizeof(GPUMaterial))
    {
        throw std::overflow_error(
            "MaterialManager capacity is too large."
        );
    }

    materials.reserve(maxMaterialCount);
    gpuMaterials.reserve(maxMaterialCount);
}

uint32_t MaterialManager::addMaterial(Material material)
{
    if (materials.size() >= maxMaterialCount)
    {
        throw std::runtime_error(
            "MaterialManager capacity exceeded."
        );
    }

    if (materials.size() >=
        std::numeric_limits<uint32_t>::max())
    {
        throw std::overflow_error(
            "Too many materials."
        );
    }

    const uint32_t index =
        static_cast<uint32_t>(materials.size());

    materials.push_back(std::move(material));

    if (uploaded)
        markDirty();

    return index;
}

void MaterialManager::updateMaterial(
    uint32_t index,
    Material material
)
{
    if (index >= materials.size())
    {
        throw std::out_of_range(
            "Invalid material index."
        );
    }

    materials[index] = std::move(material);

    if (uploaded)
        markDirty();
}

void MaterialManager::rebuildGPUMaterials()
{
    gpuMaterials.clear();
    gpuMaterials.reserve(materials.size());

    for (const Material& material : materials)
    {
        if (material.baseColorTexture &&
            !material.baseColorTexture->isUploaded())
        {
            throw std::runtime_error(
                "Base color texture is not uploaded."
            );
        }

        if (material.normalTexture &&
            !material.normalTexture->isUploaded())
        {
            throw std::runtime_error(
                "Normal texture is not uploaded."
            );
        }

        if (material.metallicRoughnessTexture &&
            !material.metallicRoughnessTexture->isUploaded())
        {
            throw std::runtime_error(
                "Metallic-roughness texture is not uploaded."
            );
        }

        if (material.occlusionTexture &&
            !material.occlusionTexture->isUploaded())
        {
            throw std::runtime_error(
                "Occlusion texture is not uploaded."
            );
        }

        if (material.emissiveTexture &&
            !material.emissiveTexture->isUploaded())
        {
            throw std::runtime_error(
                "Emissive texture is not uploaded."
            );
        }

        gpuMaterials.push_back(
            makeGPUMaterial(material)
        );
    }
}


void MaterialManager::upload(VulkanUploadQueue& uploadQueue)
{
    if (uploaded)
        throw std::runtime_error("Materials have already been uploaded.");

    if (materials.empty())
        throw std::runtime_error("Cannot upload an empty material collection.");

    rebuildGPUMaterials();

    const VkDeviceSize allocationSize =
        static_cast<VkDeviceSize>(maxMaterialCount) * sizeof(GPUMaterial);

    allocation = bufferPool.allocate(allocationSize, 256);

    const VkDeviceSize uploadSize =
        static_cast<VkDeviceSize>(gpuMaterials.size()) * sizeof(GPUMaterial);

    try
    {
        if (revision == std::numeric_limits<uint64_t>::max())
        {
            throw std::overflow_error(
                "Material revision counter overflow."
            );
        }
        uploadQueue.enqueueBufferUpload(
            bufferPool,
            allocation,
            gpuMaterials.data(),
            uploadSize
        );
    }
    catch (...)
    {
        bufferPool.release(allocation);
        allocation = {};
        throw;
    }

    uploaded = true;
    pendingUpload = true;
    uploadQueued = true;

    ++revision;
    queuedRevision = revision;
}

void MaterialManager::enqueuePendingUploads(
    VulkanUploadQueue& uploadQueue
)
{
    if (!uploaded)
        throw std::runtime_error("Material buffer has not been initialized.");

    if (!pendingUpload || uploadQueued)
        return;

    rebuildGPUMaterials();

    const VkDeviceSize uploadSize =
        static_cast<VkDeviceSize>(gpuMaterials.size()) * sizeof(GPUMaterial);

    uploadQueue.enqueueBufferUpload(
        bufferPool,
        allocation,
        gpuMaterials.data(),
        uploadSize,
        0,
        lastUseTimelineValue
    );

    // Do not clear pendingUpload here.
    uploadQueued = true;
    queuedRevision = revision;
}

void MaterialManager::onUploadsSubmitted(uint64_t timelineValue)
{
    if (!uploadQueued)
    {
        throw std::runtime_error(
            "MaterialManager has no queued upload to acknowledge."
        );
    }

    if (timelineValue == 0)
    {
        throw std::invalid_argument(
            "Invalid material upload timeline value."
        );
    }

    uploadTimelineValue = std::max(
        uploadTimelineValue,
        timelineValue
    );

    uploadQueued = false;

    // Only clear pending state if the submitted data represents
    // the latest CPU-side material revision.
    if (queuedRevision == revision)
        pendingUpload = false;
}

bool MaterialManager::hasQueuedUpload() const
{
    return uploadQueued;
}

void MaterialManager::markUsed(uint64_t timelineValue)
{
    if (!uploaded)
        return;

    lastUseTimelineValue = std::max(
        lastUseTimelineValue,
        timelineValue
    );

    bufferPool.markUsed(
        allocation,
        timelineValue
    );

    for (const Material& material : materials)
    {
        if (material.baseColorTexture)
            material.baseColorTexture->markUsed(timelineValue);

        if (material.normalTexture)
            material.normalTexture->markUsed(timelineValue);

        if (material.metallicRoughnessTexture)
            material.metallicRoughnessTexture->markUsed(timelineValue);

        if (material.occlusionTexture)
            material.occlusionTexture->markUsed(timelineValue);

        if (material.emissiveTexture)
            material.emissiveTexture->markUsed(timelineValue);
    }
}

const Material& MaterialManager::getMaterial(
    uint32_t index
) const
{
    if (index >= materials.size())
    {
        throw std::out_of_range(
            "Invalid material index."
        );
    }

    return materials[index];
}

uint32_t MaterialManager::getMaterialCount() const
{
    return static_cast<uint32_t>(materials.size());
}

uint32_t MaterialManager::getMaxMaterialCount() const
{
    return maxMaterialCount;
}

bool MaterialManager::isUploaded() const
{
    return uploaded;
}

bool MaterialManager::hasPendingUploads() const
{
    return pendingUpload;
}

VkBuffer MaterialManager::getGPUBuffer() const
{
    return uploaded
        ? bufferPool.getBuffer(allocation)
        : VK_NULL_HANDLE;
}

VkDeviceSize MaterialManager::getGPUOffset() const
{
    return uploaded
        ? bufferPool.getOffset(allocation)
        : 0;
}

VkDeviceSize MaterialManager::getGPUSize() const
{
    return uploaded
        ? bufferPool.getSize(allocation)
        : 0;
}

VkDescriptorBufferInfo MaterialManager::getDescriptorInfo() const
{
    if (!uploaded)
    {
        throw std::runtime_error(
            "Material buffer has not been uploaded."
        );
    }

    VkDescriptorBufferInfo info{};

    info.buffer = bufferPool.getBuffer(allocation);
    info.offset = bufferPool.getOffset(allocation);
    info.range = bufferPool.getSize(allocation);

    return info;
}

void MaterialManager::markDirty()
{
    if (revision == std::numeric_limits<uint64_t>::max())
    {
        throw std::overflow_error(
            "Material revision counter overflow."
        );
    }

    ++revision;
    pendingUpload = true;
}
