
#pragma once

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>

#include <cstddef>
#include <cstdint>

class VulkanContext;
class VulkanCommandBuffer;

class VulkanBuffer
{
public:
    VulkanBuffer(
        VulkanContext& context,
        VkDeviceSize size,
        VkBufferUsageFlags usage,
        VmaMemoryUsage memoryUsage = VMA_MEMORY_USAGE_AUTO,
        VmaAllocationCreateFlags allocationFlags = 0,
        bool persistentMapping = false
    );

    ~VulkanBuffer();

    VulkanBuffer(const VulkanBuffer&) = delete;
    VulkanBuffer& operator=(const VulkanBuffer&) = delete;

    void* map();
    void unmap();

    bool isPersistentlyMapped() const;

    void write(
        const void* data,
        VkDeviceSize size,
        VkDeviceSize offset = 0
    );

    void read(
        void* destination,
        VkDeviceSize size,
        VkDeviceSize offset = 0
    );

    void copyTo(
        VulkanCommandBuffer& commandBuffer,
        VulkanBuffer& destination,
        VkDeviceSize size,
        VkDeviceSize sourceOffset = 0,
        VkDeviceSize destinationOffset = 0
    ) const;

    // Call after submitting GPU work that uses this buffer.
    void markUsed(uint64_t timelineValue) noexcept;

    uint64_t getLastUseTimelineValue() const;

    VkBuffer getHandle() const;
    VmaAllocation getAllocation() const;
    VkDeviceSize getSize() const;
    VkBufferUsageFlags getUsage() const;
    VkDeviceAddress getDeviceAddress() const;

private:
    void validateRange(VkDeviceSize size, VkDeviceSize offset) const;

private:
    VulkanContext& context;

    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;

    bool persistentMapping = false;

    VkDeviceSize bufferSize = 0;
    VkBufferUsageFlags usage = 0;

    void* mappedMemory = nullptr;

    uint64_t lastUseTimelineValue = 0;
};
