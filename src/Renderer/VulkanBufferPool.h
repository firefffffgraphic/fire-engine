
#pragma once

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>

#include <cstdint>
#include <map>
#include <memory>
#include <unordered_map>
#include <vector>

class VulkanContext;
class VulkanBuffer;
class VulkanUploadContext;

class VulkanBufferPool
{
public:
    struct Allocation
    {
        uint64_t id = 0;
        uint32_t blockIndex = UINT32_MAX;
        VkDeviceSize offset = 0;
        VkDeviceSize size = 0;

        bool isValid() const
        {
            return id != 0;
        }
    };

    VulkanBufferPool(
        VulkanContext& context,
        VkDeviceSize blockSize,
        VkBufferUsageFlags usage,
        VmaMemoryUsage memoryUsage = VMA_MEMORY_USAGE_AUTO
    );

    ~VulkanBufferPool();

    VulkanBufferPool(const VulkanBufferPool&) = delete;
    VulkanBufferPool& operator=(const VulkanBufferPool&) = delete;

    Allocation allocate(
        VkDeviceSize size,
        VkDeviceSize alignment = 16
    );

    void release(const Allocation& allocation);

    void upload(
        VulkanUploadContext& uploadContext,
        const Allocation& allocation,
        const void* data,
        VkDeviceSize size,
        VkDeviceSize relativeOffset = 0
    );

    void markUsed(
        const Allocation& allocation,
        uint64_t timelineValue
    );

    // Reclaim allocations whose last GPU use has completed.
    void collect(uint64_t completedTimelineValue);

    VkBuffer getBuffer(const Allocation& allocation) const;
    VkDeviceSize getOffset(const Allocation& allocation) const;
    VkDeviceSize getSize(const Allocation& allocation) const;

    VkBufferUsageFlags getUsage() const;

    VkDeviceSize getTotalCapacity() const;
    VkDeviceSize getTotalFreeSize() const;
    uint32_t getBlockCount() const;

private:
    struct Block
    {
        std::unique_ptr<VulkanBuffer> buffer;
        std::map<VkDeviceSize, VkDeviceSize> freeRanges;
    };

    struct ActiveAllocation
    {
        Allocation allocation;
        uint64_t lastUseTimelineValue = 0;
    };

    struct PendingRelease
    {
        Allocation allocation;
        uint64_t retireTimelineValue = 0;
    };

private:
    static VkDeviceSize alignUp(
        VkDeviceSize value,
        VkDeviceSize alignment
    );

    Block& createBlock(VkDeviceSize minimumSize);

    bool tryAllocate(
        uint32_t blockIndex,
        VkDeviceSize size,
        VkDeviceSize alignment,
        Allocation& result
    );

    void freeRange(const Allocation& allocation);

    const ActiveAllocation& validate(
        const Allocation& allocation
    ) const;

    ActiveAllocation& validate(
        const Allocation& allocation
    );

private:
    VulkanContext& context;

    const VkDeviceSize blockSize;
    const VkBufferUsageFlags usage;
    const VmaMemoryUsage memoryUsage;

    std::vector<Block> blocks;

    std::unordered_map<uint64_t, ActiveAllocation> activeAllocations;
    std::vector<PendingRelease> pendingReleases;

    uint64_t nextAllocationId = 1;
};
