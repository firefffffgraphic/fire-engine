
#include "VulkanStaticBufferArena.h"

#include "VulkanContext.h"
#include "VulkanUploadContext.h"

#include <stdexcept>
#include <limits>

VulkanStaticBufferArena::VulkanStaticBufferArena(
    VulkanContext& context,
    VkDeviceSize capacity,
    VkBufferUsageFlags usage
)
    : buffer(
        context,
        capacity,
        usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO,
        0,
        false
    ),
    capacity(capacity)
{
    if (capacity == 0)
    {
        throw std::runtime_error(
            "Static buffer arena capacity cannot be zero."
        );
    }

    if (usage == 0)
    {
        throw std::runtime_error(
            "Static buffer arena usage cannot be zero."
        );
    }
}

VkDeviceSize VulkanStaticBufferArena::alignUp(
    VkDeviceSize value,
    VkDeviceSize alignment
) const
{
    if (alignment == 0)
    {
        throw std::runtime_error(
            "Arena alignment cannot be zero."
        );
    }

    const VkDeviceSize remainder = value % alignment;

    if (remainder == 0)
        return value;

    const VkDeviceSize padding = alignment - remainder;

    if (value > std::numeric_limits<VkDeviceSize>::max() - padding)
    {
        throw std::runtime_error(
            "Static buffer arena alignment overflow."
        );
    }

    return value + padding;
}

VulkanStaticBufferArena::Allocation
VulkanStaticBufferArena::allocate(
    VkDeviceSize size,
    VkDeviceSize alignment
)
{
    if (size == 0)
    {
        throw std::runtime_error(
            "Cannot allocate zero bytes from static buffer arena."
        );
    }

    const VkDeviceSize offset = alignUp(usedSize, alignment);

    if (offset > capacity || size > capacity - offset)
    {
        throw std::runtime_error(
            "Static buffer arena out of memory."
        );
    }

    usedSize = offset + size;

    return { offset, size };
}

void VulkanStaticBufferArena::upload(
    VulkanUploadContext& uploadContext,
    const Allocation& allocation,
    const void* data,
    VkDeviceSize size,
    VkDeviceSize relativeOffset
)
{
    if (!allocation.isValid())
    {
        throw std::runtime_error(
            "Invalid static buffer arena allocation."
        );
    }

    if (data == nullptr)
    {
        throw std::runtime_error(
            "Cannot upload null data."
        );
    }

    if (relativeOffset > allocation.size ||
        size > allocation.size - relativeOffset)
    {
        throw std::runtime_error(
            "Static buffer arena upload exceeds allocation."
        );
    }

    if (allocation.offset > usedSize ||
        allocation.size > usedSize - allocation.offset)
    {
        throw std::runtime_error(
            "Static buffer arena allocation is invalid."
        );
    }

    uploadContext.upload(
        data,
        size,
        buffer,
        allocation.offset + relativeOffset
    );
}

void VulkanStaticBufferArena::markUsed(uint64_t timelineValue)
{
    buffer.markUsed(timelineValue);
}

VkBuffer VulkanStaticBufferArena::getHandle() const
{
    return buffer.getHandle();
}

VkDeviceSize VulkanStaticBufferArena::getCapacity() const
{
    return capacity;
}

VkDeviceSize VulkanStaticBufferArena::getUsedSize() const
{
    return usedSize;
}

VkDeviceSize VulkanStaticBufferArena::getRemainingSize() const
{
    return capacity - usedSize;
}
