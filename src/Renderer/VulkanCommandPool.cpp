
#include "VulkanCommandPool.h"
#include "VulkanContext.h"

#include <stdexcept>
#include <iostream>

VulkanCommandPool::VulkanCommandPool(VulkanContext& context)
    : context(context)
{
    VkCommandPoolCreateInfo poolInfo{};

    poolInfo.sType =
        VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;

    poolInfo.flags =
        VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;

    poolInfo.queueFamilyIndex =
        context.getGraphicsQueueFamily();

    if (vkCreateCommandPool(
        context.getDevice(),
        &poolInfo,
        nullptr,
        &commandPool
    ) != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to create Vulkan command pool!"
        );
    }

    std::cout << "Vulkan command pool created!\n";
}

VulkanCommandPool::~VulkanCommandPool()
{
    if (commandPool != VK_NULL_HANDLE)
    {
        vkDestroyCommandPool(
            context.getDevice(),
            commandPool,
            nullptr
        );

        commandPool = VK_NULL_HANDLE;
    }
}

void VulkanCommandPool::reset()
{
    if (commandPool == VK_NULL_HANDLE)
        throw std::runtime_error("Cannot reset a null command pool");

    VkResult result = vkResetCommandPool(
        context.getDevice(),
        commandPool,
        0
    );

    if (result != VK_SUCCESS)
        throw std::runtime_error("Failed to reset Vulkan command pool");
}

VkCommandPool VulkanCommandPool::getHandle() const
{
    return commandPool;
}

