
#pragma once

#include <vulkan/vulkan.h>
#include <cstdint>

class VulkanContext;

class VulkanReadbackBuffer
{
public:
    VulkanReadbackBuffer(
        VulkanContext& context,
        VkDeviceSize size
    );

    ~VulkanReadbackBuffer();

    VulkanReadbackBuffer(const VulkanReadbackBuffer&) = delete;
    VulkanReadbackBuffer& operator=(const VulkanReadbackBuffer&) = delete;

    VkBuffer getBuffer() const;

    void read(void* destination, VkDeviceSize size) const;

private:
    uint32_t findMemoryType(
        uint32_t typeFilter,
        VkMemoryPropertyFlags properties
    ) const;

    VulkanContext& context;

    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;

    VkDeviceSize bufferSize = 0;
};
