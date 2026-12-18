
#pragma once

#include <cstdint>

#include "VulkanCommandPool.h"
#include "VulkanCommandBuffer.h"
#include "VulkanRenderTarget.h"
#include "VulkanBufferArena.h"
#include "VulkanBuffer.h"
#include "FrameConstants.h"

class VulkanContext;

class VulkanFrameData
{
public:
    VulkanFrameData(
        VulkanContext& context,
        uint32_t width,
        uint32_t height,
        VkDeviceSize dynamicVertexCapacity,
        VkDeviceSize dynamicIndexCapacity
    );

    ~VulkanFrameData();

    VulkanFrameData(const VulkanFrameData&) = delete;
    VulkanFrameData& operator=(const VulkanFrameData&) = delete;

    void resizeRenderTarget(uint32_t width, uint32_t height);

    // Update the CPU-written constants for this frame slot. The slot is
    // only reused after its previous GPU submission has completed.
    void writeFrameConstants(const FrameConstants& constants);
    VkDeviceAddress getFrameConstantsDeviceAddress() const;

    void begin(uint64_t completedTimelineValue);
    void end();

    bool isRecording() const;

    void beginPresentation();
    void endPresentation();

    bool isPresentationRecording() const;

    VulkanRenderTarget& getRenderTarget();

    VulkanCommandBuffer& getRenderCommandBuffer();
    VulkanCommandBuffer& getPresentCommandBuffer();

    VulkanCommandPool& getCommandPool();

    VulkanBufferArena& getDynamicVertexArena();
    VulkanBufferArena& getDynamicIndexArena();

    void markUsed(uint64_t timelineValue);
    uint64_t getLastUseTimelineValue() const;

    // GPU timestamp profiling.
    void markGpuTimestampSubmitted(uint64_t timelineValue);
    void collectGpuTime(uint64_t completedTimelineValue);
    bool consumeGpuTimeMs(double& milliseconds);

private:
    // Must outlive all resources that use the device.
    VulkanContext& context;

    VulkanCommandPool commandPool;

    VulkanRenderTarget renderTarget;

    VulkanBufferArena dynamicVertexArena;
    VulkanBufferArena dynamicIndexArena;

    // One host-visible constants buffer per frame-in-flight slot.
    VulkanBuffer frameConstantsBuffer;
    VkDeviceAddress frameConstantsDeviceAddress = 0;

    VulkanCommandBuffer renderCommandBuffer;
    VulkanCommandBuffer presentCommandBuffer;

    uint64_t lastUseTimelineValue = 0;

    // GPU timestamp query resources.
    VkQueryPool timestampQueryPool = VK_NULL_HANDLE;

    uint32_t timestampValidBits = 0;
    double timestampPeriodNs = 0.0;

    uint64_t gpuTimestampTimelineValue = 0;

    bool gpuTimestampPending = false;
    bool hasNewGpuTime = false;

    double latestGpuTimeMs = 0.0;

    bool recording = false;
    bool presentationRecording = false;
};
