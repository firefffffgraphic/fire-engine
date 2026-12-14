
#pragma once

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>

class VulkanContext;

class VulkanRenderTarget
{
public:
    VulkanRenderTarget(
        VulkanContext& context,
        uint32_t width,
        uint32_t height
    );

    ~VulkanRenderTarget();

    VulkanRenderTarget(const VulkanRenderTarget&) = delete;
    VulkanRenderTarget& operator=(const VulkanRenderTarget&) = delete;

    void resize(uint32_t width, uint32_t height);

    VkImage getColorImage() const;
    VkImageView getColorImageView() const;

    VkImage getDepthImage() const;
    VkImageView getDepthImageView() const;

    VkFormat getColorFormat() const;
    VkFormat getDepthFormat() const;

    VkExtent2D getExtent() const;

    bool hasBeenInitialized() const;
    void markInitialized();

private:
    void initialize();
    void cleanup();

    VkFormat findDepthFormat() const;

    void createImage(
        VkFormat format,
        VkImageUsageFlags usage,
        VkImageAspectFlags aspect,
        VkImage& image,
        VmaAllocation& allocation,
        VkImageView& imageView
    );

private:
    VulkanContext& context;

    uint32_t width;
    uint32_t height;

    bool initialized = false;

    VkFormat colorFormat = VK_FORMAT_R8G8B8A8_UNORM;
    VkFormat depthFormat = VK_FORMAT_UNDEFINED;

    VkImage colorImage = VK_NULL_HANDLE;
    VmaAllocation colorAllocation = VK_NULL_HANDLE;
    VkImageView colorImageView = VK_NULL_HANDLE;

    VkImage depthImage = VK_NULL_HANDLE;
    VmaAllocation depthAllocation = VK_NULL_HANDLE;
    VkImageView depthImageView = VK_NULL_HANDLE;
};
