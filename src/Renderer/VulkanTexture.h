#pragma once

#include <vulkan/vulkan.h>

#include "VulkanSampler.h"

#include <vk_mem_alloc.h>

#include <cstdint>
#include <vector>

class VulkanContext;
class VulkanUploadContext;
class VulkanDescriptors;

enum class TextureFiltering
{
    Nearest,
    Linear
};

enum class TextureColorSpace
{
    Linear,
    SRGB
};

// Owns one 2D texture and its bindless descriptor slot.
// The VulkanDescriptors instance must outlive this texture.
class VulkanTexture
{
public:
    VulkanTexture(
        VulkanContext& context,
        VulkanDescriptors& descriptors,
        uint32_t width,
        uint32_t height,
        TextureFiltering filtering = TextureFiltering::Linear,
        TextureColorSpace colorSpace = TextureColorSpace::Linear
    );

    // Creates a texture using an explicit GPU format and precomputed mip count.
    // Intended for block-compressed assets such as BC5 and BC7 DDS files.
    VulkanTexture(
        VulkanContext& context,
        VulkanDescriptors& descriptors,
        uint32_t width,
        uint32_t height,
        VkFormat format,
        uint32_t mipLevels,
        TextureFiltering filtering = TextureFiltering::Linear
    );

    ~VulkanTexture();

    VulkanTexture(const VulkanTexture&) = delete;
    VulkanTexture& operator=(const VulkanTexture&) = delete;

    // Uploads tightly packed width * height * 4 RGBA8 bytes.
    // Generates the complete mip chain on the GPU.
    uint64_t upload(
        VulkanUploadContext& uploadContext,
        const void* rgba8Pixels,
        VkDeviceSize byteSize
    );

    // Uploads an already-compressed mip chain (BC5/BC7). Offsets and sizes
    // describe each tightly packed mip payload in the supplied data block.
    uint64_t uploadCompressed(
        VulkanUploadContext& uploadContext,
        const void* compressedData,
        VkDeviceSize byteSize,
        const std::vector<VkDeviceSize>& mipOffsets,
        const std::vector<VkDeviceSize>& mipSizes
    );

    uint64_t uploadUncompressed(
        VulkanUploadContext& uploadContext,
        const void* data,
        VkDeviceSize byteSize,
        const std::vector<VkDeviceSize>& mipOffsets,
        const std::vector<VkDeviceSize>& mipSizes
    );

    // Call with the graphics queue timeline value after submitting
    // work that may sample this texture.
    void markUsed(uint64_t timelineValue);

    VkImage getImage() const { return image; }
    VkImageView getImageView() const { return imageView; }
    VkSampler getSampler() const { return sampler.getHandle(); }
    VkFormat getFormat() const { return format; }

    uint32_t getWidth() const { return width; }
    uint32_t getHeight() const { return height; }
    uint32_t getMipLevels() const { return mipLevels; }

    uint32_t getDescriptorIndex() const { return descriptorIndex; }
    bool isUploaded() const { return uploaded; }

private:
    static uint32_t calculateMipLevels(uint32_t width, uint32_t height);

    void createImage();
    void createImageView();
    void createSampler(TextureFiltering filtering);

    VulkanContext& context;
    VulkanDescriptors& descriptors;

    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mipLevels = 1;

    VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;

    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView imageView = VK_NULL_HANDLE;

    VulkanSampler sampler;

    uint32_t descriptorIndex = UINT32_MAX;
    uint64_t lastUseTimelineValue = 0;

    bool uploaded = false;
};
