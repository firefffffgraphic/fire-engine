
#pragma once

#include <vulkan/vulkan.h>

#include <vector>
#include <memory>
#include <cstdint>

class VulkanContext;
class VulkanWindow;
class VulkanSwapchain;
class VulkanSync;
class VulkanFrameData;
class VulkanQueue;

class VulkanPresenter
{
public:
    VulkanPresenter(
        VulkanContext& context,
        VulkanWindow& window,
        VulkanSwapchain& swapchain,
        VulkanSync& sync,
        std::vector<std::unique_ptr<VulkanFrameData>>& frames,
        VulkanQueue& queue
    );

    ~VulkanPresenter();

    VulkanPresenter(const VulkanPresenter&) = delete;
    VulkanPresenter& operator=(const VulkanPresenter&) = delete;

    VulkanFrameData* beginFrame();
    void submitFrame();
    bool presentLatestCompletedFrame();

private:

    bool hasPresentedOnCurrentSwapchain = false;
    struct PendingFrame
    {
        uint32_t frameIndex = 0;
        uint64_t renderValue = 0;
        uint64_t sequence = 0;
    };

    struct AcquireRecord
    {
        bool pending = false;
        bool completesFirstPresentation = false;

        uint32_t imageIndex = 0;
        uint64_t swapchainGeneration = 0;
    };

    struct RetiredSwapchain
    {
        VkSwapchainKHR handle = VK_NULL_HANDLE;
        std::vector<VkSemaphore> renderFinishedSemaphores;
    };

    bool isFramePending(uint32_t frameIndex) const;

    void recreateSwapchain();

    void processAcquireCompletions();
    void destroyRetiredSwapchains();

    VulkanContext& context;
    VulkanWindow& window;
    VulkanSwapchain& swapchain;
    VulkanSync& sync;
    std::vector<std::unique_ptr<VulkanFrameData>>& frames;
    VulkanQueue& queue;

    std::vector<VkImageLayout> imageLayouts;
    std::vector<PendingFrame> pendingFrames;

    std::vector<AcquireRecord> acquireRecords;
    std::vector<RetiredSwapchain> retiredSwapchains;

    uint32_t nextFrameIndex = 0;
    uint32_t activeFrameIndex = 0;

    uint64_t nextSequence = 1;
    uint64_t lastPresentedSequence = 0;

    uint64_t swapchainGeneration = 0;

    uint32_t acquiredImageIndex = 0;
    uint32_t firstPresentedImageIndex = 0;

    bool firstPresentationPending = false;
    bool frameActive = false;
    bool recreateAfterPresent = false;
};
