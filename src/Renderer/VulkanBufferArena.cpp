
#include "VulkanBufferArena.h"

#include "VulkanContext.h"

#include <stdexcept>
#include <limits>

VulkanBufferArena::VulkanBufferArena(
    VulkanContext& context,
    VkDeviceSize capacity,
    VkBufferUsageFlags usage
)
    : buffer(
        context,
        capacity,
        usage,
        VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
        true
    ),
    capacity(capacity)
{
    if (capacity == 0)
    {
        throw std::invalid_argument(
            "VulkanBufferArena capacity cannot be zero."
        );
    }

    if (usage == 0)
    {
        throw std::invalid_argument(
            "VulkanBufferArena usage cannot be zero."
        );
    }
}

VkDeviceSize VulkanBufferArena::alignUp(
    VkDeviceSize value,
    VkDeviceSize alignment
) const
{
    if (alignment == 0)
    {
        throw std::invalid_argument(
            "Buffer arena alignment cannot be zero."
        );
    }

    const VkDeviceSize remainder = value % alignment;

    if (remainder == 0)
        return value;

    const VkDeviceSize padding = alignment - remainder;

    if (value > std::numeric_limits<VkDeviceSize>::max() - padding)
    {
        throw std::overflow_error(
            "Buffer arena alignment overflow."
        );
    }

    return value + padding;
}

VulkanBufferArena::Allocation VulkanBufferArena::allocate(
    VkDeviceSize size,
    VkDeviceSize alignment
)
{
    if (size == 0)
    {
        throw std::invalid_argument(
            "Cannot allocate zero bytes from buffer arena."
        );
    }

    const VkDeviceSize alignedOffset =
        alignUp(usedSize, alignment);

    if (alignedOffset > capacity ||
        size > capacity - alignedOffset)
    {
        throw std::runtime_error(
            "VulkanBufferArena is out of memory."
        );
    }

    Allocation allocation{};
    allocation.offset = alignedOffset;
    allocation.size = size;

    usedSize = alignedOffset + size;

    return allocation;
}

void VulkanBufferArena::write(
    const Allocation& allocation,
    const void* data,
    VkDeviceSize size,
    VkDeviceSize relativeOffset
)
{
    if (!allocation.isValid())
    {
        throw std::invalid_argument(
            "Invalid buffer arena allocation."
        );
    }

    if (relativeOffset > allocation.size ||
        size > allocation.size - relativeOffset)
    {
        throw std::out_of_range(
            "Write exceeds buffer arena allocation."
        );
    }

    if (allocation.offset > usedSize ||
        allocation.size > usedSize - allocation.offset)
    {
        throw std::out_of_range(
            "Allocation does not belong to the used arena region."
        );
    }

    buffer.write(
        data,
        size,
        allocation.offset + relativeOffset
    );
}

void VulkanBufferArena::markUsed(uint64_t timelineValue)
{
    buffer.markUsed(timelineValue);
}

void VulkanBufferArena::reset()
{
    usedSize = 0;
}

VkBuffer VulkanBufferArena::getHandle() const
{
    return buffer.getHandle();
}

VkDeviceSize VulkanBufferArena::getCapacity() const
{
    return capacity;
}

VkDeviceSize VulkanBufferArena::getUsedSize() const
{
    return usedSize;
}

VkDeviceSize VulkanBufferArena::getRemainingSize() const
{
    return capacity - usedSize;
}
