#include "VulkanUploadContext.h"

#include "VulkanContext.h"
#include "VulkanQueue.h"
#include "VulkanCommandPool.h"
#include "VulkanCommandBuffer.h"
#include "VulkanBuffer.h"

#include <stdexcept>
#include <string>

VulkanUploadContext::VulkanUploadContext(
    VulkanContext& context,
    VulkanQueue& queue,
    uint32_t framesInFlight
)
    : context(context),
    queue(queue)
{
    if (framesInFlight == 0)
    {
        throw std::invalid_argument(
            "VulkanUploadContext requires at least one upload slot."
        );
    }

    slots.resize(framesInFlight);

    for (auto& slot : slots)
    {
        slot.commandPool =
            std::make_unique<VulkanCommandPool>(context);

        slot.commandBuffer =
            std::make_unique<VulkanCommandBuffer>(
                context,
                *slot.commandPool
            );
    }
}

VulkanUploadContext::~VulkanUploadContext()
{
    // Ensure no GPU operation is still using our staging buffers.
    uint64_t latestValue = 0;

    for (const auto& slot : slots)
    {
        if (slot.retireValue > latestValue)
            latestValue = slot.retireValue;
    }

    if (latestValue != 0)
    {
        try
        {
            queue.waitForValue(latestValue);
        }
        catch (...)
        {
            // Keep destruction safe even if timeline waiting fails.
            vkDeviceWaitIdle(context.getDevice());
        }
    }
}

void VulkanUploadContext::begin()
{
    if (recording)
    {
        throw std::runtime_error(
            "Upload context is already recording."
        );
    }

    UploadSlot& slot = slots[currentSlot];

    // Wait until the previous upload using this slot has finished.
    if (slot.retireValue != 0)
    {
        queue.waitForValue(slot.retireValue);
    }

    // Previous GPU work is complete, so staging buffers can
    // now be safely destroyed.
    slot.stagingBuffers.clear();

    // Clear destination tracking from the previous batch.
    slot.destinationBuffers.clear();

    slot.retireValue = 0;

    // Reset and begin recording the command buffer.
    slot.commandBuffer->reset();
    slot.commandBuffer->begin(
        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    );

    recording = true;
}

void VulkanUploadContext::upload(
    const void* data,
    VkDeviceSize size,
    VulkanBuffer& destination,
    VkDeviceSize destinationOffset
)
{
    if (!recording)
    {
        throw std::runtime_error(
            "Call VulkanUploadContext::begin() before uploading."
        );
    }

    if (data == nullptr)
    {
        throw std::invalid_argument(
            "Upload source data cannot be null."
        );
    }

    if (size == 0)
    {
        throw std::invalid_argument(
            "Upload size cannot be zero."
        );
    }

    UploadSlot& slot = slots[currentSlot];

    auto stagingBuffer = std::make_unique<VulkanBuffer>(
        context,
        size,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
    );

    // Upload data into CPU-visible memory.
    stagingBuffer->write(data, size);

    // Record the GPU copy and its destination visibility barrier.
    stagingBuffer->copyTo(
        *slot.commandBuffer,
        destination,
        size,
        0,
        destinationOffset
    );

    // Keep this buffer alive until the GPU finishes the copy.
    slot.stagingBuffers.push_back(std::move(stagingBuffer));

    // Remember the destination so we can mark it after submission.
    slot.destinationBuffers.push_back(&destination);
}

uint64_t VulkanUploadContext::submit()
{
    if (!recording)
        throw std::runtime_error(
            "Upload context is not recording."
        );

    UploadSlot& slot = slots[currentSlot];

    slot.commandBuffer->end();

    queue.submit(
        *slot.commandBuffer,
        {},
        {},
        {},
        VK_NULL_HANDLE
    );

    // Get the timeline value assigned to this submission.
    const uint64_t retireValue =
        queue.getLastSubmittedValue();

    slot.retireValue = retireValue;

    // The GPU is using these staging buffers for the copy.
    for (auto& stagingBuffer : slot.stagingBuffers)
    {
        stagingBuffer->markUsed(retireValue);
    }

    // The GPU is also using the destination buffers.
    for (VulkanBuffer* destination : slot.destinationBuffers)
    {
        if (destination)
            destination->markUsed(retireValue);
    }

    slot.destinationBuffers.clear();

    recording = false;

    const uint64_t submittedValue = retireValue;

    currentSlot = (currentSlot + 1) %
        static_cast<uint32_t>(slots.size());

    return submittedValue;
}

bool VulkanUploadContext::isRecording() const
{
    return recording;
}