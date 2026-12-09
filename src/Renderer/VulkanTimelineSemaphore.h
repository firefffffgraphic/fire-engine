
#pragma once

#include <vulkan/vulkan.h>
#include <cstdint>

class VulkanContext;

class VulkanTimelineSemaphore
{
public:
    explicit VulkanTimelineSemaphore(VulkanContext& context);
    ~VulkanTimelineSemaphore();

    VulkanTimelineSemaphore(const VulkanTimelineSemaphore&) = delete;
    VulkanTimelineSemaphore& operator=(const VulkanTimelineSemaphore&) = delete;

    VkSemaphore getHandle() const;

    uint64_t getValue() const;

    void wait(uint64_t value) const;

private:
    VulkanContext& context;
    VkSemaphore semaphore = VK_NULL_HANDLE;
};
