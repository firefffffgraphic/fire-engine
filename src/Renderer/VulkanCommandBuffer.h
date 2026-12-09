
#pragma once

#include <vulkan/vulkan.h>

class VulkanContext;
class VulkanCommandPool;
class VulkanRenderTarget;
class VulkanReadbackBuffer;
class VulkanCommandBuffer
{
public:
    VulkanCommandBuffer(
        VulkanContext& context,
        VulkanCommandPool& pool
    );

    ~VulkanCommandBuffer();

    VulkanCommandBuffer(const VulkanCommandBuffer&) = delete;
    VulkanCommandBuffer& operator=(const VulkanCommandBuffer&) = delete;

    void begin(
        VkCommandBufferUsageFlags flags = 0
    );

    void end();

    void reset();

    VkCommandBuffer getHandle() const;

    void beginRendering(
        VulkanRenderTarget& renderTarget,
        const VkClearColorValue& clearColor
    );

    void endRendering();

    void copyColorToBuffer(
        VulkanRenderTarget& renderTarget,
        VulkanReadbackBuffer& readbackBuffer
    );

    void blitToSwapchainImage(
        VulkanRenderTarget& renderTarget,
        VkImage swapchainImage,
        VkImageLayout oldSwapchainLayout,
        VkExtent2D swapchainExtent
    );

private:
    VulkanContext& context;
    VulkanCommandPool& pool;

    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;

    bool recording = false;

};
