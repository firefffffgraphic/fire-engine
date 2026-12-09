
#include "VulkanTimelineSemaphore.h"
#include "VulkanContext.h"

#include <iostream>
#include <stdexcept>

VulkanTimelineSemaphore::VulkanTimelineSemaphore(
    VulkanContext& context
)
    : context(context)
{
    VkSemaphoreTypeCreateInfo typeInfo{};
    typeInfo.sType =
        VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;

    typeInfo.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    typeInfo.initialValue = 0;

    VkSemaphoreCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    createInfo.pNext = &typeInfo;

    VkResult result = vkCreateSemaphore(
        context.getDevice(),
        &createInfo,
        nullptr,
        &semaphore
    );

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to create timeline semaphore: " +
            std::to_string(result)
        );
    }

    std::cout << "Vulkan timeline semaphore created!\n";
}

VulkanTimelineSemaphore::~VulkanTimelineSemaphore()
{
    if (semaphore != VK_NULL_HANDLE)
    {
        vkDestroySemaphore(
            context.getDevice(),
            semaphore,
            nullptr
        );
    }
}

VkSemaphore VulkanTimelineSemaphore::getHandle() const
{
    return semaphore;
}

uint64_t VulkanTimelineSemaphore::getValue() const
{
    uint64_t value = 0;

    VkResult result = vkGetSemaphoreCounterValue(
        context.getDevice(),
        semaphore,
        &value
    );

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to query timeline semaphore value: " +
            std::to_string(result)
        );
    }

    return value;
}

void VulkanTimelineSemaphore::wait(uint64_t value) const
{
    VkSemaphoreWaitInfo waitInfo{};
    waitInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    waitInfo.semaphoreCount = 1;
    waitInfo.pSemaphores = &semaphore;
    waitInfo.pValues = &value;

    VkResult result = vkWaitSemaphores(
        context.getDevice(),
        &waitInfo,
        UINT64_MAX
    );

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to wait for timeline semaphore: " +
            std::to_string(result)
        );
    }
}
