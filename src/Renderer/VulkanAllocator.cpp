#define VMA_IMPLEMENTATION
#include "VulkanAllocator.h"

#include "VulkanContext.h"

#include <stdexcept>
#include <string>

VulkanAllocator::VulkanAllocator(VulkanContext& context)
{
    VmaAllocatorCreateInfo createInfo{};

    createInfo.instance = context.getInstance();
    createInfo.physicalDevice = context.getPhysicalDevice();
    createInfo.device = context.getDevice();
    createInfo.vulkanApiVersion = VK_API_VERSION_1_3;
    createInfo.flags |= VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;

    VkResult result = vmaCreateAllocator(
        &createInfo,
        &allocator
    );

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to create VMA allocator. VkResult: " +
            std::to_string(result)
        );
    }
}

VulkanAllocator::~VulkanAllocator()
{
    if (allocator != VK_NULL_HANDLE)
    {
        vmaDestroyAllocator(allocator);
        allocator = VK_NULL_HANDLE;
    }
}

VmaAllocator VulkanAllocator::getHandle() const
{
    return allocator;
}