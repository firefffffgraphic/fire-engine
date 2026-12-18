
#include "VulkanFrameData.h"

#include "VulkanContext.h"

#include <array>
#include <vector>
#include <stdexcept>

VulkanFrameData::VulkanFrameData(
    VulkanContext& context,
    uint32_t width,
    uint32_t height,
    VkDeviceSize dynamicVertexCapacity,
    VkDeviceSize dynamicIndexCapacity
)
    : context(context),
    commandPool(context),
    renderTarget(context, width, height),
    dynamicVertexArena(
        context,
        dynamicVertexCapacity,
        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
    ),
    dynamicIndexArena(
        context,
        dynamicIndexCapacity,
        VK_BUFFER_USAGE_INDEX_BUFFER_BIT
    ),
    frameConstantsBuffer(
        context,
        sizeof(FrameConstants),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
        true
    ),
    renderCommandBuffer(context, commandPool),
    presentCommandBuffer(context, commandPool)
{
    // Cache the address once. The buffer is not reallocated during the
    // lifetime of this frame slot, so the address remains stable.
    frameConstantsDeviceAddress =
        frameConstantsBuffer.getDeviceAddress();

    // Get timestamp conversion information.
    VkPhysicalDeviceProperties properties{};

    vkGetPhysicalDeviceProperties(
        context.getPhysicalDevice(),
        &properties
    );

    timestampPeriodNs = properties.limits.timestampPeriod;

    if (!properties.limits.timestampComputeAndGraphics ||
        timestampPeriodNs <= 0.0)
    {
        return;
    }

    // Query timestamp support for the graphics queue family.
    uint32_t queueFamilyCount = 0;

    vkGetPhysicalDeviceQueueFamilyProperties(
        context.getPhysicalDevice(),
        &queueFamilyCount,
        nullptr
    );

    std::vector<VkQueueFamilyProperties> queueFamilies(
        queueFamilyCount
    );

    vkGetPhysicalDeviceQueueFamilyProperties(
        context.getPhysicalDevice(),
        &queueFamilyCount,
        queueFamilies.data()
    );

    const uint32_t graphicsFamily =
        context.getGraphicsQueueFamily();

    if (graphicsFamily >= queueFamilies.size())
        return;

    timestampValidBits =
        queueFamilies[graphicsFamily].timestampValidBits;

    // Timestamp queries are optional.
    if (timestampValidBits == 0)
        return;

    VkQueryPoolCreateInfo createInfo{};

    createInfo.sType =
        VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;

    createInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    createInfo.queryCount = 2;

    if (vkCreateQueryPool(
        context.getDevice(),
        &createInfo,
        nullptr,
        &timestampQueryPool
    ) != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to create GPU timestamp query pool."
        );
    }
}

VulkanFrameData::~VulkanFrameData()
{
    if (timestampQueryPool != VK_NULL_HANDLE)
    {
        vkDestroyQueryPool(
            context.getDevice(),
            timestampQueryPool,
            nullptr
        );

        timestampQueryPool = VK_NULL_HANDLE;
    }
}

void VulkanFrameData::begin(uint64_t completedTimelineValue)
{
    if (recording)
    {
        throw std::runtime_error(
            "Cannot begin a frame that is already recording."
        );
    }

    if (lastUseTimelineValue > completedTimelineValue)
    {
        throw std::runtime_error(
            "Cannot reuse frame: GPU is still using its resources."
        );
    }

    // Collect the previous frame's timestamp before resetting queries.
    collectGpuTime(completedTimelineValue);

    commandPool.reset();

    renderCommandBuffer.begin();

    if (timestampQueryPool != VK_NULL_HANDLE)
    {
        VkCommandBuffer cmd =
            renderCommandBuffer.getHandle();

        // Reset both timestamp queries for this recording.
        vkCmdResetQueryPool(
            cmd,
            timestampQueryPool,
            0,
            2
        );

        // Start measuring GPU execution.
        vkCmdWriteTimestamp(
            cmd,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            timestampQueryPool,
            0
        );
    }

    recording = true;
}

void VulkanFrameData::end()
{
    if (!recording)
    {
        throw std::runtime_error(
            "Cannot end a frame that is not recording."
        );
    }

    if (timestampQueryPool != VK_NULL_HANDLE)
    {
        // Finish measuring GPU execution.
        vkCmdWriteTimestamp(
            renderCommandBuffer.getHandle(),
            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
            timestampQueryPool,
            1
        );
    }

    renderCommandBuffer.end();

    recording = false;
}

bool VulkanFrameData::isRecording() const
{
    return recording;
}

void VulkanFrameData::beginPresentation()
{
    if (recording)
    {
        throw std::runtime_error(
            "Cannot begin presentation while rendering is recording."
        );
    }

    if (presentationRecording)
    {
        throw std::runtime_error(
            "Presentation command buffer is already recording."
        );
    }

    presentCommandBuffer.reset();
    presentCommandBuffer.begin();

    presentationRecording = true;
}

void VulkanFrameData::endPresentation()
{
    if (!presentationRecording)
    {
        throw std::runtime_error(
            "Presentation command buffer is not recording."
        );
    }

    presentCommandBuffer.end();

    presentationRecording = false;
}

bool VulkanFrameData::isPresentationRecording() const
{
    return presentationRecording;
}

void VulkanFrameData::writeFrameConstants(
    const FrameConstants& constants
)
{
    frameConstantsBuffer.write(
        &constants,
        sizeof(FrameConstants)
    );
}

VkDeviceAddress VulkanFrameData::getFrameConstantsDeviceAddress() const
{
    if (frameConstantsDeviceAddress == 0)
    {
        throw std::runtime_error(
            "Frame constants buffer has no valid device address."
        );
    }

    return frameConstantsDeviceAddress;
}

VulkanRenderTarget& VulkanFrameData::getRenderTarget()
{
    return renderTarget;
}

VulkanCommandBuffer& VulkanFrameData::getRenderCommandBuffer()
{
    return renderCommandBuffer;
}

VulkanCommandBuffer& VulkanFrameData::getPresentCommandBuffer()
{
    return presentCommandBuffer;
}

VulkanCommandPool& VulkanFrameData::getCommandPool()
{
    return commandPool;
}

VulkanBufferArena& VulkanFrameData::getDynamicVertexArena()
{
    return dynamicVertexArena;
}

VulkanBufferArena& VulkanFrameData::getDynamicIndexArena()
{
    return dynamicIndexArena;
}

void VulkanFrameData::markUsed(uint64_t timelineValue)
{
    if (timelineValue > lastUseTimelineValue)
        lastUseTimelineValue = timelineValue;

    dynamicVertexArena.markUsed(timelineValue);
    dynamicIndexArena.markUsed(timelineValue);
    frameConstantsBuffer.markUsed(timelineValue);
}

uint64_t VulkanFrameData::getLastUseTimelineValue() const
{
    return lastUseTimelineValue;
}

void VulkanFrameData::markGpuTimestampSubmitted(
    uint64_t timelineValue
)
{
    if (timestampQueryPool == VK_NULL_HANDLE)
        return;

    gpuTimestampTimelineValue = timelineValue;
    gpuTimestampPending = true;
}

void VulkanFrameData::collectGpuTime(
    uint64_t completedTimelineValue
)
{
    if (!gpuTimestampPending)
        return;

    // Never read query results before the submission completes.
    if (gpuTimestampTimelineValue > completedTimelineValue)
        return;

    std::array<uint64_t, 2> timestamps{};

    const VkResult result = vkGetQueryPoolResults(
        context.getDevice(),
        timestampQueryPool,
        0,
        2,
        sizeof(timestamps),
        timestamps.data(),
        sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT
    );

    if (result == VK_NOT_READY)
        return;

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to retrieve GPU timestamp query results."
        );
    }

    uint64_t elapsedTicks = 0;

    if (timestampValidBits >= 64)
    {
        elapsedTicks = timestamps[1] - timestamps[0];
    }
    else
    {
        const uint64_t mask =
            (uint64_t(1) << timestampValidBits) - 1;

        elapsedTicks =
            (timestamps[1] - timestamps[0]) & mask;
    }

    // Convert GPU timestamp ticks to milliseconds.
    latestGpuTimeMs =
        static_cast<double>(elapsedTicks) *
        timestampPeriodNs / 1'000'000.0;

    hasNewGpuTime = true;
    gpuTimestampPending = false;
}

bool VulkanFrameData::consumeGpuTimeMs(double& milliseconds)
{
    if (!hasNewGpuTime)
        return false;

    milliseconds = latestGpuTimeMs;
    hasNewGpuTime = false;

    return true;
}

void VulkanFrameData::resizeRenderTarget(
    uint32_t width,
    uint32_t height)
{
    if (recording || presentationRecording)
    {
        throw std::runtime_error(
            "Cannot resize a frame while it is recording."
        );
    }

    commandPool.reset();

    renderTarget.resize(width, height);
}
