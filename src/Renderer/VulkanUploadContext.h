#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <memory>
#include <vector>

class VulkanContext;
class VulkanQueue;
class VulkanCommandPool;
class VulkanCommandBuffer;
class VulkanBuffer;

class VulkanUploadContext
{
public:
    VulkanUploadContext(
        VulkanContext& context,
        VulkanQueue& queue,
        uint32_t framesInFlight = 3
    );

    ~VulkanUploadContext();

    VulkanUploadContext(const VulkanUploadContext&) = delete;
    VulkanUploadContext& operator=(const VulkanUploadContext&) = delete;

    void begin();

    void upload(
        const void* data,
        VkDeviceSize size,
        VulkanBuffer& destination,
        VkDeviceSize destinationOffset = 0
    );

    // Uploads mip level zero and generates the remaining mip levels.
    // The complete image is transitioned to SHADER_READ_ONLY_OPTIMAL.
    void uploadImage(
        const void* data,
        VkDeviceSize size,
        VkImage destination,
        VkExtent3D extent,
        uint32_t mipLevels,
        VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT
    );

    // Uploads every precompressed BC5/BC7 mip directly; no blitting or mip generation.
    void uploadCompressedImage(
        const void* data,
        VkDeviceSize size,
        VkImage destination,
        VkExtent3D extent,
        VkFormat format,
        const std::vector<VkDeviceSize>& mipOffsets,
        const std::vector<VkDeviceSize>& mipSizes,
        VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT
    );

    // Uploads an uncompressed RG16F mip chain directly.
    // No mip generation or blitting is performed.
    void uploadUncompressedImage(
        const void* data,
        VkDeviceSize size,
        VkImage destination,
        VkExtent3D extent,
        VkFormat format,
        const std::vector<VkDeviceSize>& mipOffsets,
        const std::vector<VkDeviceSize>& mipSizes,
        VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT
    );

    // Uploads a precomputed RGBA16F cubemap.
// Payload ordering: face-major, then mip-major.
// mipOffsets and mipSizes contain 6 * mipLevels entries.
    void uploadCubeImage(
        const void* data,
        VkDeviceSize size,
        VkImage destination,
        VkExtent3D extent,
        VkFormat format,
        const std::vector<VkDeviceSize>& mipOffsets,
        const std::vector<VkDeviceSize>& mipSizes,
        VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT
    );

    // Discards an upload batch that has not been submitted.
    void abort();

    uint64_t submit();

    bool isRecording() const;

private:
    struct UploadSlot
    {
        std::unique_ptr<VulkanCommandPool> commandPool;
        std::unique_ptr<VulkanCommandBuffer> commandBuffer;

        std::vector<std::unique_ptr<VulkanBuffer>> stagingBuffers;

        // Buffers receiving uploaded data.
        std::vector<VulkanBuffer*> destinationBuffers;

        uint64_t retireValue = 0;
    };

    VulkanContext& context;
    VulkanQueue& queue;

    std::vector<UploadSlot> slots;

    uint32_t currentSlot = 0;
    bool recording = false;
};
