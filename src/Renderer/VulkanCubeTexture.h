#pragma once

#include <vulkan/vulkan.h>

#include "VulkanSampler.h"

#include <vk_mem_alloc.h>

#include <cstdint>
#include <vector>

class VulkanContext;
class VulkanUploadContext;

// Owns one precomputed RGBA16F cubemap.
// Does not allocate a bindless texture descriptor.
class VulkanCubeTexture
{
public:
    VulkanCubeTexture(
        VulkanContext& context,
        uint32_t size,
        uint32_t mipLevels
    );

    ~VulkanCubeTexture();

    VulkanCubeTexture(const VulkanCubeTexture&) = delete;
    VulkanCubeTexture& operator=(const VulkanCubeTexture&) = delete;

    // Upload layout: face-major, then mip-major.
    // mipOffsets and mipSizes contain 6 * mipLevels entries.
    uint64_t upload(
        VulkanUploadContext& uploadContext,
        const void* data,
        VkDeviceSize byteSize,
        const std::vector<VkDeviceSize>& mipOffsets,
        const std::vector<VkDeviceSize>& mipSizes
    );

    // Call with the graphics queue timeline value after submitting
    // work that may sample this cubemap.
    void markUsed(uint64_t timelineValue);

    VkImage getImage() const { return image; }
    VkImageView getImageView() const { return imageView; }
    VkSampler getSampler() const { return sampler.getHandle(); }
    VkFormat getFormat() const { return format; }

    uint32_t getSize() const { return size; }
    uint32_t getMipLevels() const { return mipLevels; }

    bool isUploaded() const { return uploaded; }

private:
    void createImage();
    void createImageView();
    void createSampler();

    VulkanContext& context;

    uint32_t size = 0;
    uint32_t mipLevels = 0;

    VkFormat format = VK_FORMAT_R16G16B16A16_SFLOAT;

    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView imageView = VK_NULL_HANDLE;

    VulkanSampler sampler;

    uint64_t lastUseTimelineValue = 0;
    bool uploaded = false;
};