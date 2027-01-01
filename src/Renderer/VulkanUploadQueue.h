
#pragma once

#include "VulkanBufferPool.h"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <vector>

class VulkanUploadContext;
class VulkanQueue;

class VulkanUploadQueue
{
public:
    VulkanUploadQueue(
        VulkanUploadContext& uploadContext,
        VulkanQueue& queue
    );

    VulkanUploadQueue(const VulkanUploadQueue&) = delete;
    VulkanUploadQueue& operator=(const VulkanUploadQueue&) = delete;

    void enqueueBufferUpload(
        VulkanBufferPool& bufferPool,
        const VulkanBufferPool::Allocation& allocation,
        const void* data,
        VkDeviceSize size,
        VkDeviceSize relativeOffset = 0,
        uint64_t waitTimelineValue = 0
    );

    // Submits all pending uploads in one batch.
    // Returns 0 if the queue is empty.
    uint64_t processUploads();

    bool hasPendingUploads() const;
    uint32_t getPendingUploadCount() const;

private:
    struct UploadJob
    {
        VulkanBufferPool* bufferPool = nullptr;
        VulkanBufferPool::Allocation allocation{};

        std::vector<uint8_t> data;

        VkDeviceSize relativeOffset = 0;
        uint64_t waitTimelineValue = 0;
    };

    VulkanUploadContext& uploadContext;
    VulkanQueue& queue;

    std::vector<UploadJob> pendingJobs;
};
