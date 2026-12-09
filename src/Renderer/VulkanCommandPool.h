
#pragma once

#include <vulkan/vulkan.h>

class VulkanContext;

class VulkanCommandPool
{
public:
    explicit VulkanCommandPool(VulkanContext& context);
    ~VulkanCommandPool();

    VulkanCommandPool(const VulkanCommandPool&) = delete;
    VulkanCommandPool& operator=(const VulkanCommandPool&) = delete;

    void reset();

    VkCommandPool getHandle() const;

private:
    VulkanContext& context;
    VkCommandPool commandPool = VK_NULL_HANDLE;
};
