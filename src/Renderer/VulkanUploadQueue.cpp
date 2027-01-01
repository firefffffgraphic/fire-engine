
#include "VulkanUploadQueue.h"

#include "VulkanUploadContext.h"
#include "VulkanQueue.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

VulkanUploadQueue::VulkanUploadQueue(
    VulkanUploadContext& uploadContext,
    VulkanQueue& queue
)
    : uploadContext(uploadContext),
    queue(queue)
{
}

void VulkanUploadQueue::enqueueBufferUpload(
    VulkanBufferPool& bufferPool,
    const VulkanBufferPool::Allocation& allocation,
    const void* data,
    VkDeviceSize size,
    VkDeviceSize relativeOffset,
    uint64_t waitTimelineValue
)
{
    if (!allocation.isValid())
    {
        throw std::invalid_argument(
            "Cannot enqueue an upload for an invalid allocation."
        );
    }

    if (!data || size == 0)
    {
        throw std::invalid_argument(
            "Upload data cannot be null or empty."
        );
    }

    if (relativeOffset > allocation.size ||
        size > allocation.size - relativeOffset)
    {
        throw std::out_of_range(
            "Upload exceeds the buffer allocation."
        );
    }

    if (size > std::numeric_limits<size_t>::max())
    {
        throw std::overflow_error(
            "Upload payload is too large for CPU memory."
        );
    }

    UploadJob job{};

    job.bufferPool = &bufferPool;
    job.allocation = allocation;
    job.relativeOffset = relativeOffset;
    job.waitTimelineValue = waitTimelineValue;

    job.data.resize(static_cast<size_t>(size));

    std::memcpy(
        job.data.data(),
        data,
        static_cast<size_t>(size)
    );

    pendingJobs.push_back(std::move(job));
}

uint64_t VulkanUploadQueue::processUploads()
{
    if (pendingJobs.empty())
        return 0;

    if (uploadContext.isRecording())
    {
        throw std::runtime_error(
            "Cannot process uploads while the upload context is already recording."
        );
    }

    uint64_t requiredWaitValue = 0;

    for (const UploadJob& job : pendingJobs)
    {
        requiredWaitValue = std::max(
            requiredWaitValue,
            job.waitTimelineValue
        );
    }

    if (requiredWaitValue != 0)
        queue.waitForValue(requiredWaitValue);

    try
    {
        uploadContext.begin();

        for (const UploadJob& job : pendingJobs)
        {
            job.bufferPool->upload(
                uploadContext,
                job.allocation,
                job.data.data(),
                static_cast<VkDeviceSize>(job.data.size()),
                job.relativeOffset
            );
        }

        // Successful submission commits the batch.
        const uint64_t timelineValue =
            uploadContext.submit();

        pendingJobs.clear();

        return timelineValue;
    }
    catch (...)
    {
        // Only abort if submission has not been committed.
        if (uploadContext.isRecording())
            uploadContext.abort();

        // Jobs remain available for retry.
        throw;
    }
}
bool VulkanUploadQueue::hasPendingUploads() const
{
    return !pendingJobs.empty();
}

uint32_t VulkanUploadQueue::getPendingUploadCount() const
{
    return static_cast<uint32_t>(pendingJobs.size());
}
