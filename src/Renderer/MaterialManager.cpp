
#include "MaterialManager.h"

#include <limits>
#include <stdexcept>
#include <utility>

MaterialManager::MaterialManager(
    VulkanStaticBufferArena& arena,
    VulkanUploadContext& uploadContext
)
    : arena(arena),
    uploadContext(uploadContext)
{
}

uint32_t MaterialManager::addMaterial(Material material)
{
    if (uploaded)
    {
        throw std::runtime_error(
            "Cannot add materials after GPU upload."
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

    return index;
}

uint64_t MaterialManager::upload()
{
    if (uploaded)
    {
        throw std::runtime_error(
            "Materials have already been uploaded."
        );
    }

    if (materials.empty())
    {
        throw std::runtime_error(
            "Cannot upload an empty material collection."
        );
    }

    gpuMaterials.clear();
    gpuMaterials.reserve(materials.size());

    for (const Material& material : materials)
    {
        // Every assigned texture must already have a valid
        // bindless descriptor index.
        if (material.baseColorTexture &&
            !material.baseColorTexture->isUploaded())
            throw std::runtime_error("Base color texture is not uploaded.");

        if (material.normalTexture &&
            !material.normalTexture->isUploaded())
            throw std::runtime_error("Normal texture is not uploaded.");

        if (material.metallicRoughnessTexture &&
            !material.metallicRoughnessTexture->isUploaded())
            throw std::runtime_error("Metallic-roughness texture is not uploaded.");

        if (material.occlusionTexture &&
            !material.occlusionTexture->isUploaded())
            throw std::runtime_error("Occlusion texture is not uploaded.");

        if (material.emissiveTexture &&
            !material.emissiveTexture->isUploaded())
            throw std::runtime_error("Emissive texture is not uploaded.");

        gpuMaterials.push_back(makeGPUMaterial(material));
    }

    const VkDeviceSize byteSize =
        static_cast<VkDeviceSize>(gpuMaterials.size()) *
        sizeof(GPUMaterial);

    allocation = arena.allocate(byteSize, 256);

    if (!allocation.isValid())
    {
        throw std::runtime_error(
            "Failed to allocate GPU material buffer space."
        );
    }

    uploadContext.begin();

    arena.upload(
        uploadContext,
        allocation,
        gpuMaterials.data(),
        byteSize
    );

    uploadTimelineValue = uploadContext.submit();

    uploaded = true;

    return uploadTimelineValue;
}

const Material& MaterialManager::getMaterial(uint32_t index) const
{
    if (index >= materials.size())
        throw std::out_of_range("Invalid material index.");

    return materials[index];
}

uint32_t MaterialManager::getMaterialCount() const
{
    return static_cast<uint32_t>(materials.size());
}

bool MaterialManager::isUploaded() const
{
    return uploaded;
}

VkBuffer MaterialManager::getGPUBuffer() const
{
    return uploaded ? arena.getHandle() : VK_NULL_HANDLE;
}

VkDeviceSize MaterialManager::getGPUOffset() const
{
    return allocation.offset;
}

VkDeviceSize MaterialManager::getGPUSize() const
{
    return allocation.size;
}

VkDescriptorBufferInfo MaterialManager::getDescriptorInfo() const
{
    if (!uploaded)
        throw std::runtime_error(
            "Material buffer has not been uploaded."
        );

    VkDescriptorBufferInfo info{};
    info.buffer = arena.getHandle();
    info.offset = allocation.offset;
    info.range = allocation.size;

    return info;
}

void MaterialManager::markUsed(uint64_t timelineValue)
{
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

    arena.markUsed(timelineValue);
}
