
#pragma once

#include <vulkan/vulkan.h>

#include <vector>
#include <cstdint>

class VulkanContext;

class VulkanSync
{
public:
    VulkanSync(
        VulkanContext& context,
        uint32_t framesInFlight,
        uint32_t swapchainImageCount
    );

    ~VulkanSync();

    VulkanSync(const VulkanSync&) = delete;
    VulkanSync& operator=(const VulkanSync&) = delete;

    void waitForFrame();
    void waitForImage(uint32_t imageIndex);

    bool isFrameReady() const;
    bool isAcquireFenceReady(uint32_t frameIndex) const;

    void resetFrameFence();
    void resetAcquireFence();
    void resetAcquireFence(uint32_t frameIndex);

    void markImageInFlight(uint32_t imageIndex);
    void advanceFrame();

    VkSemaphore getImageAvailableSemaphore() const;
    VkSemaphore getRenderFinishedSemaphore(uint32_t imageIndex) const;

    VkFence getInFlightFence() const;
    VkFence getAcquireFence() const;
    VkFence getAcquireFence(uint32_t frameIndex) const;

    uint32_t getCurrentFrame() const;
    uint32_t getFramesInFlight() const;

    // Creates new swapchain-dependent synchronization resources.
    // Transfers ownership of the old render-finished semaphores
    // to the caller. The caller must destroy them when safe.
    std::vector<VkSemaphore> recreateSwapchainResources(
        uint32_t swapchainImageCount
    );

private:
    void createSyncObjects(uint32_t swapchainImageCount);
    void cleanup();

private:
    VulkanContext& context;

    uint32_t framesInFlight = 0;
    uint32_t currentFrame = 0;

    // Frame-slot synchronization.
    std::vector<VkSemaphore> imageAvailableSemaphores;
    std::vector<VkFence> inFlightFences;
    std::vector<VkFence> acquireFences;

    // Swapchain-image synchronization.
    std::vector<VkSemaphore> renderFinishedSemaphores;
    std::vector<VkFence> imagesInFlight;
};
