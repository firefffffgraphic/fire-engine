
#include "VulkanBufferPool.h"

#include "VulkanBuffer.h"
#include "VulkanContext.h"
#include "VulkanUploadContext.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <iterator>
#include <utility>

VulkanBufferPool::VulkanBufferPool(
    VulkanContext& context,
    VkDeviceSize blockSize,
    VkBufferUsageFlags usage,
    VmaMemoryUsage memoryUsage
)
    : context(context),
    blockSize(blockSize),
    usage(usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT),
    memoryUsage(memoryUsage)
{
    if (blockSize == 0)
    {
        throw std::invalid_argument(
            "VulkanBufferPool block size cannot be zero."
        );
    }

    if (usage == 0)
    {
        throw std::invalid_argument(
            "VulkanBufferPool usage cannot be zero."
        );
    }
}

VulkanBufferPool::~VulkanBufferPool() = default;

VkDeviceSize VulkanBufferPool::alignUp(
    VkDeviceSize value,
    VkDeviceSize alignment
)
{
    if (alignment == 0)
    {
        throw std::invalid_argument(
            "VulkanBufferPool alignment cannot be zero."
        );
    }

    const VkDeviceSize remainder = value % alignment;

    if (remainder == 0)
        return value;

    const VkDeviceSize padding = alignment - remainder;

    if (value > std::numeric_limits<VkDeviceSize>::max() - padding)
    {
        throw std::overflow_error(
            "VulkanBufferPool alignment overflow."
        );
    }

    return value + padding;
}

VulkanBufferPool::Block& VulkanBufferPool::createBlock(
    VkDeviceSize minimumSize
)
{
    const VkDeviceSize newBlockSize =
        std::max(blockSize, minimumSize);

    Block block;

    block.buffer = std::make_unique<VulkanBuffer>(
        context,
        newBlockSize,
        usage,
        memoryUsage
    );

    block.freeRanges.emplace(0, newBlockSize);

    blocks.push_back(std::move(block));

    return blocks.back();
}

bool VulkanBufferPool::tryAllocate(
    uint32_t blockIndex,
    VkDeviceSize size,
    VkDeviceSize alignment,
    Allocation& result
)
{
    Block& block = blocks[blockIndex];

    for (auto it = block.freeRanges.begin();
        it != block.freeRanges.end();
        ++it)
    {
        const VkDeviceSize rangeOffset = it->first;
        const VkDeviceSize rangeSize = it->second;

        const VkDeviceSize alignedOffset =
            alignUp(rangeOffset, alignment);

        if (alignedOffset < rangeOffset)
            continue;

        const VkDeviceSize padding =
            alignedOffset - rangeOffset;

        if (padding > rangeSize)
            continue;

        const VkDeviceSize remaining =
            rangeSize - padding;

        if (size > remaining)
            continue;

        const VkDeviceSize rangeEnd =
            rangeOffset + rangeSize;

        const VkDeviceSize allocationEnd =
            alignedOffset + size;

        block.freeRanges.erase(it);

        // Preserve the free space before the allocation.
        if (padding != 0)
        {
            block.freeRanges.emplace(
                rangeOffset,
                padding
            );
        }

        // Preserve the free space after the allocation.
        if (allocationEnd < rangeEnd)
        {
            block.freeRanges.emplace(
                allocationEnd,
                rangeEnd - allocationEnd
            );
        }

        result.id = nextAllocationId++;
        result.blockIndex = blockIndex;
        result.offset = alignedOffset;
        result.size = size;

        if (result.id == 0)
        {
            throw std::overflow_error(
                "VulkanBufferPool allocation ID overflow."
            );
        }

        return true;
    }

    return false;
}

VulkanBufferPool::Allocation VulkanBufferPool::allocate(
    VkDeviceSize size,
    VkDeviceSize alignment
)
{
    if (size == 0)
    {
        throw std::invalid_argument(
            "Cannot allocate a zero-sized buffer range."
        );
    }

    if (alignment == 0)
    {
        throw std::invalid_argument(
            "Allocation alignment cannot be zero."
        );
    }
    if (nextAllocationId == 0)
    {
        throw std::overflow_error(
            "VulkanBufferPool allocation ID space exhausted."
        );
    }

    Allocation allocation{};

    for (uint32_t i = 0;
        i < static_cast<uint32_t>(blocks.size());
        ++i)
    {
        if (tryAllocate(i, size, alignment, allocation))
        {
            activeAllocations.emplace(
                allocation.id,
                ActiveAllocation{ allocation, 0 }
            );

            return allocation;
        }
    }

    const VkDeviceSize requiredSize =
        alignUp(size, alignment);

    createBlock(requiredSize);

    const uint32_t blockIndex =
        static_cast<uint32_t>(blocks.size() - 1);

    if (!tryAllocate(
        blockIndex,
        size,
        alignment,
        allocation))
    {
        throw std::runtime_error(
            "Failed to allocate from a newly created buffer block."
        );
    }

    activeAllocations.emplace(
        allocation.id,
        ActiveAllocation{ allocation, 0 }
    );

    return allocation;
}

const VulkanBufferPool::ActiveAllocation&
VulkanBufferPool::validate(
    const Allocation& allocation
) const
{
    if (!allocation.isValid())
    {
        throw std::invalid_argument(
            "Invalid VulkanBufferPool allocation."
        );
    }

    auto it = activeAllocations.find(allocation.id);

    if (it == activeAllocations.end())
    {
        throw std::runtime_error(
            "VulkanBufferPool allocation is no longer active."
        );
    }

    const Allocation& stored = it->second.allocation;

    if (stored.blockIndex != allocation.blockIndex ||
        stored.offset != allocation.offset ||
        stored.size != allocation.size)
    {
        throw std::runtime_error(
            "VulkanBufferPool allocation handle does not match."
        );
    }

    return it->second;
}

VulkanBufferPool::ActiveAllocation&
VulkanBufferPool::validate(
    const Allocation& allocation
)
{
    return const_cast<ActiveAllocation&>(
        static_cast<const VulkanBufferPool&>(*this).validate(allocation)
        );
}

void VulkanBufferPool::release(
    const Allocation& allocation
)
{
    const ActiveAllocation& active = validate(allocation);

    pendingReleases.push_back({
        active.allocation,
        active.lastUseTimelineValue
        });

    activeAllocations.erase(allocation.id);
}

void VulkanBufferPool::upload(
    VulkanUploadContext& uploadContext,
    const Allocation& allocation,
    const void* data,
    VkDeviceSize size,
    VkDeviceSize relativeOffset
)
{
    const ActiveAllocation& active = validate(allocation);

    if (data == nullptr && size != 0)
    {
        throw std::invalid_argument(
            "VulkanBufferPool upload received null data."
        );
    }

    if (relativeOffset > allocation.size ||
        size > allocation.size - relativeOffset)
    {
        throw std::out_of_range(
            "VulkanBufferPool upload exceeds allocation bounds."
        );
    }

    if (size == 0)
        return;

    uploadContext.upload(
        data,
        size,
        *blocks[active.allocation.blockIndex].buffer,
        active.allocation.offset + relativeOffset
    );
}

void VulkanBufferPool::markUsed(
    const Allocation& allocation,
    uint64_t timelineValue
)
{
    ActiveAllocation& active = validate(allocation);

    active.lastUseTimelineValue =
        std::max(
            active.lastUseTimelineValue,
            timelineValue
        );

    blocks[active.allocation.blockIndex].buffer->markUsed(
        timelineValue
    );
}

void VulkanBufferPool::freeRange(
    const Allocation& allocation
)
{
    Block& block = blocks[allocation.blockIndex];

    VkDeviceSize offset = allocation.offset;
    VkDeviceSize size = allocation.size;

    auto next = block.freeRanges.lower_bound(offset);

    // Merge with the preceding free range.
    if (next != block.freeRanges.begin())
    {
        auto previous = std::prev(next);

        const VkDeviceSize previousEnd =
            previous->first + previous->second;

        if (previousEnd == offset)
        {
            offset = previous->first;
            size += previous->second;

            block.freeRanges.erase(previous);
        }
    }

    // Merge with the following free range.
    next = block.freeRanges.lower_bound(offset);

    if (next != block.freeRanges.end())
    {
        const VkDeviceSize allocationEnd = offset + size;

        if (allocationEnd == next->first)
        {
            size += next->second;
            block.freeRanges.erase(next);
        }
    }

    block.freeRanges.emplace(offset, size);
}

void VulkanBufferPool::collect(
    uint64_t completedTimelineValue
)
{
    for (size_t i = 0; i < pendingReleases.size();)
    {
        const PendingRelease& pending = pendingReleases[i];

        if (pending.retireTimelineValue <= completedTimelineValue)
        {
            freeRange(pending.allocation);

            pendingReleases[i] = pendingReleases.back();
            pendingReleases.pop_back();
        }
        else
        {
            ++i;
        }
    }
}

VkBuffer VulkanBufferPool::getBuffer(
    const Allocation& allocation
) const
{
    const ActiveAllocation& active = validate(allocation);

    return blocks[active.allocation.blockIndex].buffer->getHandle();
}

VkDeviceSize VulkanBufferPool::getOffset(
    const Allocation& allocation
) const
{
    return validate(allocation).allocation.offset;
}

VkDeviceSize VulkanBufferPool::getSize(
    const Allocation& allocation
) const
{
    return validate(allocation).allocation.size;
}

VkBufferUsageFlags VulkanBufferPool::getUsage() const
{
    return usage;
}

VkDeviceSize VulkanBufferPool::getTotalCapacity() const
{
    VkDeviceSize total = 0;

    for (const Block& block : blocks)
        total += block.buffer->getSize();

    return total;
}

VkDeviceSize VulkanBufferPool::getTotalFreeSize() const
{
    VkDeviceSize total = 0;

    for (const Block& block : blocks)
    {
        for (const auto& range : block.freeRanges)
            total += range.second;
    }

    return total;
}

uint32_t VulkanBufferPool::getBlockCount() const
{
    return static_cast<uint32_t>(blocks.size());
}
