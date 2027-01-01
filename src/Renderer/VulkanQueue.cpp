
#include "VulkanQueue.h"

#include "VulkanContext.h"
#include "VulkanCommandBuffer.h"

#include <stdexcept>
#include <string>
#include <iostream>

VulkanQueue::VulkanQueue(VulkanContext& context)
    : context(context),
    timelineSemaphore(context)
{
    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;

    VkResult result = vkCreateFence(
        context.getDevice(),
        &fenceInfo,
        nullptr,
        &immediateFence
    );

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to create immediate fence."
        );
    }

    std::cout << "Vulkan queue created!\n";
}

VulkanQueue::~VulkanQueue()
{
    // Ensure every submission using this queue has completed
    // before destroying its timeline semaphore.
    if (nextTimelineValue != 0)
    {
        try
        {
            timelineSemaphore.wait(nextTimelineValue);
        }
        catch (...)
        {
            // Last-resort shutdown safety.
            vkDeviceWaitIdle(context.getDevice());
        }
    }

    if (immediateFence != VK_NULL_HANDLE)
    {
        vkDestroyFence(
            context.getDevice(),
            immediateFence,
            nullptr
        );

        immediateFence = VK_NULL_HANDLE;
    }
}

void VulkanQueue::submitAndWait(
    VulkanCommandBuffer& commandBuffer
)
{
    VkResult result = vkWaitForFences(
        context.getDevice(),
        1,
        &immediateFence,
        VK_TRUE,
        UINT64_MAX
    );

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to wait for immediate fence."
        );
    }

    result = vkResetFences(
        context.getDevice(),
        1,
        &immediateFence
    );

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to reset immediate fence."
        );
    }

    try
    {
        submit(
            commandBuffer,
            {},
            {},
            {},
            immediateFence
        );
    }
    catch (...)
    {
        // The fence was reset but the submission failed.
        // Recreate it in the signaled state so it can be reused.
        vkDestroyFence(
            context.getDevice(),
            immediateFence,
            nullptr
        );

        immediateFence = VK_NULL_HANDLE;

        VkFenceCreateInfo fenceInfo{};
        fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;

        const VkResult recreateResult = vkCreateFence(
            context.getDevice(),
            &fenceInfo,
            nullptr,
            &immediateFence
        );

        if (recreateResult != VK_SUCCESS)
        {
            throw std::runtime_error(
                "Submission failed and immediate fence recreation failed: " +
                std::to_string(recreateResult)
            );
        }

        throw;
    }

    result = vkWaitForFences(
        context.getDevice(),
        1,
        &immediateFence,
        VK_TRUE,
        UINT64_MAX
    );

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed waiting for immediate submission."
        );
    }
}

void VulkanQueue::submit(
    VulkanCommandBuffer& commandBuffer,
    const std::vector<VkSemaphore>& waitSemaphores,
    const std::vector<VkPipelineStageFlags>& waitStages,
    const std::vector<VkSemaphore>& signalSemaphores,
    VkFence fence
)
{
    if (waitSemaphores.size() != waitStages.size())
    {
        throw std::runtime_error(
            "Wait semaphore count does not match wait stage count."
        );
    }

    const uint64_t signalValue = nextTimelineValue + 1;

    // Build wait semaphore submission information.
    std::vector<VkSemaphoreSubmitInfo> waitInfos;
    waitInfos.reserve(waitSemaphores.size());

    for (size_t i = 0; i < waitSemaphores.size(); ++i)
    {
        VkSemaphoreSubmitInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;

        info.semaphore = waitSemaphores[i];

        // These are binary semaphores.
        info.value = 0;

        // Convert the existing legacy stage mask to Synchronization2.
        info.stageMask =
            static_cast<VkPipelineStageFlags2>(waitStages[i]);

        info.deviceIndex = 0;

        waitInfos.push_back(info);
    }

    // Build signal semaphore submission information.
    std::vector<VkSemaphoreSubmitInfo> signalInfos;
    signalInfos.reserve(signalSemaphores.size() + 1);

    for (VkSemaphore semaphore : signalSemaphores)
    {
        VkSemaphoreSubmitInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;

        info.semaphore = semaphore;
        info.value = 0;

        info.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        info.deviceIndex = 0;

        signalInfos.push_back(info);
    }

    // Append our timeline semaphore.
    VkSemaphoreSubmitInfo timelineSignalInfo{};
    timelineSignalInfo.sType =
        VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;

    timelineSignalInfo.semaphore =
        timelineSemaphore.getHandle();

    timelineSignalInfo.value = signalValue;

    timelineSignalInfo.stageMask =
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

    timelineSignalInfo.deviceIndex = 0;

    signalInfos.push_back(timelineSignalInfo);

    // Command buffer information.
    VkCommandBufferSubmitInfo commandInfo{};
    commandInfo.sType =
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;

    commandInfo.commandBuffer = commandBuffer.getHandle();
    commandInfo.deviceMask = 0;

    // Synchronization2 submission.
    VkSubmitInfo2 submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;

    submitInfo.waitSemaphoreInfoCount =
        static_cast<uint32_t>(waitInfos.size());

    submitInfo.pWaitSemaphoreInfos =
        waitInfos.empty() ? nullptr : waitInfos.data();

    submitInfo.commandBufferInfoCount = 1;
    submitInfo.pCommandBufferInfos = &commandInfo;

    submitInfo.signalSemaphoreInfoCount =
        static_cast<uint32_t>(signalInfos.size());

    submitInfo.pSignalSemaphoreInfos = signalInfos.data();

    VkResult result = vkQueueSubmit2(
        context.getGraphicsQueue(),
        1,
        &submitInfo,
        fence
    );

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to submit command buffer: " +
            std::to_string(result)
        );
    }

    // Only advance after successful submission.
    nextTimelineValue = signalValue;
}

VkSemaphore VulkanQueue::getTimelineSemaphore() const
{
    return timelineSemaphore.getHandle();
}

uint64_t VulkanQueue::getLastSubmittedValue() const
{
    return nextTimelineValue;
}

uint64_t VulkanQueue::getCompletedValue() const
{
    return timelineSemaphore.getValue();
}

void VulkanQueue::waitForValue(uint64_t value) const
{
    timelineSemaphore.wait(value);
}
