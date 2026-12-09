#include "VulkanReadbackBuffer.h"
#include "VulkanContext.h"

#include <stdexcept>
#include <cstring>

VulkanReadbackBuffer::VulkanReadbackBuffer(
    VulkanContext& context,
    VkDeviceSize size
)
    : context(context), bufferSize(size)
{
    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkResult result = vkCreateBuffer(
        context.getDevice(),
        &bufferInfo,
        nullptr,
        &buffer
    );

    if (result != VK_SUCCESS)
        throw std::runtime_error("Failed to create readback buffer.");

    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(
        context.getDevice(),
        buffer,
        &requirements
    );

    VkMemoryAllocateInfo allocationInfo{};
    allocationInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocationInfo.allocationSize = requirements.size;
    allocationInfo.memoryTypeIndex = findMemoryType(
        requirements.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
    );

    result = vkAllocateMemory(
        context.getDevice(),
        &allocationInfo,
        nullptr,
        &memory
    );

    if (result != VK_SUCCESS)
    {
        vkDestroyBuffer(context.getDevice(), buffer, nullptr);
        buffer = VK_NULL_HANDLE;
        throw std::runtime_error("Failed to allocate readback memory.");
    }

    result = vkBindBufferMemory(
        context.getDevice(),
        buffer,
        memory,
        0
    );

    if (result != VK_SUCCESS)
    {
        vkFreeMemory(context.getDevice(), memory, nullptr);
        vkDestroyBuffer(context.getDevice(), buffer, nullptr);

        memory = VK_NULL_HANDLE;
        buffer = VK_NULL_HANDLE;

        throw std::runtime_error("Failed to bind readback buffer memory.");
    }
}

VulkanReadbackBuffer::~VulkanReadbackBuffer()
{
    if (buffer != VK_NULL_HANDLE)
        vkDestroyBuffer(context.getDevice(), buffer, nullptr);

    if (memory != VK_NULL_HANDLE)
        vkFreeMemory(context.getDevice(), memory, nullptr);
}

VkBuffer VulkanReadbackBuffer::getBuffer() const
{
    return buffer;
}

void VulkanReadbackBuffer::read(
    void* destination,
    VkDeviceSize size
) const
{
    if (size > bufferSize)
        throw std::runtime_error("Readback size exceeds buffer size.");

    void* mapped = nullptr;

    VkResult result = vkMapMemory(
        context.getDevice(),
        memory,
        0,
        size,
        0,
        &mapped
    );

    if (result != VK_SUCCESS)
        throw std::runtime_error("Failed to map readback memory.");

    std::memcpy(destination, mapped, static_cast<size_t>(size));

    vkUnmapMemory(context.getDevice(), memory);
}

uint32_t VulkanReadbackBuffer::findMemoryType(
    uint32_t typeFilter,
    VkMemoryPropertyFlags properties
) const
{
    VkPhysicalDeviceMemoryProperties memoryProperties{};

    vkGetPhysicalDeviceMemoryProperties(
        context.getPhysicalDevice(),
        &memoryProperties
    );

    for (uint32_t i = 0; i < memoryProperties.memoryTypeCount; ++i)
    {
        if ((typeFilter & (1u << i)) &&
            (memoryProperties.memoryTypes[i].propertyFlags & properties)
            == properties)
        {
            return i;
        }
    }

    throw std::runtime_error("No suitable readback memory type found.");
}