#include "VulkanBuffer.h"

#include "VulkanContext.h"
#include "VulkanAllocator.h"
#include "VulkanCommandBuffer.h"

#include <cstring>
#include <stdexcept>
#include <string>

VulkanBuffer::VulkanBuffer(
    VulkanContext& context,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VmaMemoryUsage memoryUsage,
    VmaAllocationCreateFlags allocationFlags,
    bool persistentMapping
)
    : context(context),
    bufferSize(size),
    usage(usage),
    persistentMapping(persistentMapping)
{
    if (size == 0)
    {
        throw std::invalid_argument(
            "VulkanBuffer size cannot be zero."
        );
    }

    if (usage == 0)
    {
        throw std::invalid_argument(
            "VulkanBuffer usage cannot be zero."
        );
    }

    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.usage = usage;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.usage = memoryUsage;
    allocationInfo.flags = allocationFlags;

    VkResult result = vmaCreateBuffer(
        context.getAllocator().getHandle(),
        &bufferInfo,
        &allocationInfo,
        &buffer,
        &allocation,
        nullptr
    );

    if (result != VK_SUCCESS)
    {
        buffer = VK_NULL_HANDLE;
        allocation = VK_NULL_HANDLE;

        throw std::runtime_error(
            "Failed to create Vulkan buffer. VkResult: " +
            std::to_string(result)
        );
    }

    if (this->persistentMapping)
    {
        VkResult result = vmaMapMemory(
            context.getAllocator().getHandle(),
            allocation,
            &mappedMemory
        );

        if (result != VK_SUCCESS)
        {
            vmaDestroyBuffer(
                context.getAllocator().getHandle(),
                buffer,
                allocation
            );

            buffer = VK_NULL_HANDLE;
            allocation = VK_NULL_HANDLE;

            throw std::runtime_error(
                "Failed to persistently map Vulkan buffer."
            );
        }
    }
}


VulkanBuffer::~VulkanBuffer()
{
    if (buffer == VK_NULL_HANDLE ||
        allocation == VK_NULL_HANDLE)
    {
        return;
    }

    if (mappedMemory != nullptr)
    {
        vmaUnmapMemory(
            context.getAllocator().getHandle(),
            allocation
        );

        mappedMemory = nullptr;
    }

    VmaAllocator allocator =
        context.getAllocator().getHandle();

    VkBuffer bufferToDestroy = buffer;
    VmaAllocation allocationToDestroy = allocation;

    try
    {
        context.deferDeletion(
            lastUseTimelineValue,
            [allocator, bufferToDestroy, allocationToDestroy]()
            {
                vmaDestroyBuffer(
                    allocator,
                    bufferToDestroy,
                    allocationToDestroy
                );
            }
        );
    }
    catch (...)
    {
        // If enqueueing fails, wait for the GPU before
        // destroying the resource immediately.
        vkDeviceWaitIdle(context.getDevice());

        vmaDestroyBuffer(
            allocator,
            bufferToDestroy,
            allocationToDestroy
        );
    }

    buffer = VK_NULL_HANDLE;
    allocation = VK_NULL_HANDLE;
    bufferSize = 0;
}


void* VulkanBuffer::map()
{
    if (mappedMemory != nullptr)
        return mappedMemory;

    VkResult result = vmaMapMemory(
        context.getAllocator().getHandle(),
        allocation,
        &mappedMemory
    );

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to map Vulkan buffer memory."
        );
    }

    return mappedMemory;
}

void VulkanBuffer::unmap()
{
    if (mappedMemory == nullptr)
        return;

    if (persistentMapping)
        return;

    vmaUnmapMemory(
        context.getAllocator().getHandle(),
        allocation
    );

    mappedMemory = nullptr;
}

bool VulkanBuffer::isPersistentlyMapped() const
{
    return persistentMapping;
}

void VulkanBuffer::validateRange(
    VkDeviceSize size,
    VkDeviceSize offset
) const
{
    if (offset > bufferSize || size > bufferSize - offset)
    {
        throw std::out_of_range(
            "VulkanBuffer access exceeds buffer size."
        );
    }
}

void VulkanBuffer::write(
    const void* data,
    VkDeviceSize size,
    VkDeviceSize offset
)
{
    if (data == nullptr && size != 0)
    {
        throw std::invalid_argument(
            "VulkanBuffer::write received a null source."
        );
    }

    validateRange(size, offset);

    if (size == 0)
        return;

    void* destination = map();

    std::memcpy(
        static_cast<std::byte*>(destination) + offset,
        data,
        static_cast<size_t>(size)
    );

    VkResult result = vmaFlushAllocation(
        context.getAllocator().getHandle(),
        allocation,
        offset,
        size
    );

    if (result != VK_SUCCESS)
    {
        unmap();

        throw std::runtime_error(
            "Failed to flush Vulkan buffer memory. VkResult: " +
            std::to_string(result)
        );
    }

    unmap();
}

void VulkanBuffer::read(
    void* destination,
    VkDeviceSize size,
    VkDeviceSize offset
)
{
    if (destination == nullptr && size != 0)
    {
        throw std::invalid_argument(
            "VulkanBuffer::read received a null destination."
        );
    }

    validateRange(size, offset);

    if (size == 0)
        return;

    void* source = map();

    VkResult result = vmaInvalidateAllocation(
        context.getAllocator().getHandle(),
        allocation,
        offset,
        size
    );

    if (result != VK_SUCCESS)
    {
        unmap();

        throw std::runtime_error(
            "Failed to invalidate Vulkan buffer memory. VkResult: " +
            std::to_string(result)
        );
    }

    std::memcpy(
        destination,
        static_cast<const std::byte*>(source) + offset,
        static_cast<size_t>(size)
    );

    unmap();
}


void VulkanBuffer::markUsed(uint64_t timelineValue)
{
    if (timelineValue > lastUseTimelineValue)
    {
        lastUseTimelineValue = timelineValue;
    }
}

uint64_t VulkanBuffer::getLastUseTimelineValue() const
{
    return lastUseTimelineValue;
}


void VulkanBuffer::copyTo(
    VulkanCommandBuffer& commandBuffer,
    VulkanBuffer& destination,
    VkDeviceSize size,
    VkDeviceSize sourceOffset,
    VkDeviceSize destinationOffset
) const
{
    if (&context != &destination.context)
    {
        throw std::invalid_argument(
            "Cannot copy between buffers belonging to different contexts."
        );
    }

    if (this == &destination)
    {
        throw std::invalid_argument(
            "Cannot copy a buffer onto itself."
        );
    }

    if (!(usage & VK_BUFFER_USAGE_TRANSFER_SRC_BIT))
    {
        throw std::runtime_error(
            "Source buffer was not created with TRANSFER_SRC usage."
        );
    }

    if (!(destination.usage & VK_BUFFER_USAGE_TRANSFER_DST_BIT))
    {
        throw std::runtime_error(
            "Destination buffer was not created with TRANSFER_DST usage."
        );
    }

    validateRange(size, sourceOffset);
    destination.validateRange(size, destinationOffset);

    if (size == 0)
        return;

    VkBufferCopy copyRegion{};
    copyRegion.srcOffset = sourceOffset;
    copyRegion.dstOffset = destinationOffset;
    copyRegion.size = size;

    VkCommandBuffer handle = commandBuffer.getHandle();

    vkCmdCopyBuffer(
        handle,
        buffer,
        destination.buffer,
        1,
        &copyRegion
    );

    // Make the copied data visible to subsequent GPU reads.
    VkAccessFlags destinationAccess = 0;

    // Only the stages that can actually consume this buffer.
    VkPipelineStageFlags destinationStages = 0;

    constexpr VkPipelineStageFlags shaderStages =
        VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

    if (destination.usage & VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)
    {
        destinationAccess |= VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT;
        destinationStages |= VK_PIPELINE_STAGE_VERTEX_INPUT_BIT;
    }

    if (destination.usage & VK_BUFFER_USAGE_INDEX_BUFFER_BIT)
    {
        destinationAccess |= VK_ACCESS_INDEX_READ_BIT;
        destinationStages |= VK_PIPELINE_STAGE_VERTEX_INPUT_BIT;
    }

    if (destination.usage & VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT)
    {
        destinationAccess |= VK_ACCESS_UNIFORM_READ_BIT;
        destinationStages |= shaderStages;
    }

    if (destination.usage & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)
    {
        destinationAccess |=
            VK_ACCESS_SHADER_READ_BIT |
            VK_ACCESS_SHADER_WRITE_BIT;
        destinationStages |= shaderStages;
    }

    if (destination.usage & VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT)
    {
        destinationAccess |= VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
        destinationStages |= VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
    }

    // Unknown consumer: fall back to the conservative scope.
    if (destinationAccess == 0)
    {
        destinationAccess = VK_ACCESS_MEMORY_READ_BIT;
        destinationStages = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    }

    VkBufferMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = destinationAccess;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = destination.buffer;
    barrier.offset = destinationOffset;
    barrier.size = size;

    vkCmdPipelineBarrier(
        handle,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        destinationStages,
        0,
        0,
        nullptr,
        1,
        &barrier,
        0,
        nullptr
    );
}

VkBuffer VulkanBuffer::getHandle() const
{
    return buffer;
}

VmaAllocation VulkanBuffer::getAllocation() const
{
    return allocation;
}

VkDeviceSize VulkanBuffer::getSize() const
{
    return bufferSize;
}

VkBufferUsageFlags VulkanBuffer::getUsage() const
{
    return usage;
}

VkDeviceAddress VulkanBuffer::getDeviceAddress() const
{
    if (buffer == VK_NULL_HANDLE)
    {
        throw std::runtime_error(
            "Cannot query the device address of a null Vulkan buffer."
        );
    }

    if ((usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) == 0)
    {
        throw std::runtime_error(
            "VulkanBuffer was not created with "
            "VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT."
        );
    }

    VkBufferDeviceAddressInfo addressInfo{};
    addressInfo.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    addressInfo.buffer = buffer;

    const VkDeviceAddress address =
        vkGetBufferDeviceAddress(context.getDevice(), &addressInfo);

    if (address == 0)
    {
        throw std::runtime_error(
            "vkGetBufferDeviceAddress returned a null device address."
        );
    }

    return address;
}