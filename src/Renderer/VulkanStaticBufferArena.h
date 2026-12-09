
#pragma once

#include <vulkan/vulkan.h>

#include "VulkanBuffer.h"
#include <cstdint>

class VulkanContext;
class VulkanUploadContext;

class VulkanStaticBufferArena
{
public:
    struct Allocation
    {
        VkDeviceSize offset = 0;
        VkDeviceSize size = 0;

        bool isValid() const
        {
            return size != 0;
        }
    };

    VulkanStaticBufferArena(
        VulkanContext& context,
        VkDeviceSize capacity,
        VkBufferUsageFlags usage
    );

    VulkanStaticBufferArena(const VulkanStaticBufferArena&) = delete;
    VulkanStaticBufferArena& operator=(const VulkanStaticBufferArena&) = delete;

    Allocation allocate(
        VkDeviceSize size,
        VkDeviceSize alignment = 16
    );

    void upload(
        VulkanUploadContext& uploadContext,
        const Allocation& allocation,
        const void* data,
        VkDeviceSize size,
        VkDeviceSize relativeOffset = 0
    );

    void markUsed(uint64_t timelineValue);

    VkBuffer getHandle() const;

    VkDeviceSize getCapacity() const;
    VkDeviceSize getUsedSize() const;
    VkDeviceSize getRemainingSize() const;

private:
    VkDeviceSize alignUp(
        VkDeviceSize value,
        VkDeviceSize alignment
    ) const;

    VulkanBuffer buffer;

    VkDeviceSize capacity = 0;
    VkDeviceSize usedSize = 0;
};
