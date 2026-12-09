
#pragma once

#include <vulkan/vulkan.h>
#include <vector>
#include <cstdint>

#include "VulkanTimelineSemaphore.h"

class VulkanContext;
class VulkanCommandBuffer;

class VulkanQueue
{
public:
    explicit VulkanQueue(VulkanContext& context);
    ~VulkanQueue();

    VulkanQueue(const VulkanQueue&) = delete;
    VulkanQueue& operator=(const VulkanQueue&) = delete;

    void submitAndWait(VulkanCommandBuffer& commandBuffer);

    void submit(
        VulkanCommandBuffer& commandBuffer,
        const std::vector<VkSemaphore>& waitSemaphores,
        const std::vector<VkPipelineStageFlags>& waitStages,
        const std::vector<VkSemaphore>& signalSemaphores,
        VkFence fence
    );

    // Timeline semaphore access.
    VkSemaphore getTimelineSemaphore() const;

    // Most recent submission value.
    uint64_t getLastSubmittedValue() const;

    // Most recently completed submission value.
    uint64_t getCompletedValue() const;

    // Wait until a particular submission has completed.
    void waitForValue(uint64_t value) const;

private:
    VulkanContext& context;

    VulkanTimelineSemaphore timelineSemaphore;

    VkFence immediateFence = VK_NULL_HANDLE;

    uint64_t nextTimelineValue = 0;
};
