
#pragma once

#include <vulkan/vulkan.h>

#include <vector>

class VulkanContext;
class VulkanWindow;

class VulkanSwapchain
{
public:
    VulkanSwapchain(
        VulkanContext& context,
        VulkanWindow& window
    );

    ~VulkanSwapchain();

    VulkanSwapchain(const VulkanSwapchain&) = delete;
    VulkanSwapchain& operator=(const VulkanSwapchain&) = delete;

    VkSwapchainKHR getHandle() const;
    VkFormat getFormat() const;
    VkColorSpaceKHR getColorSpace() const;
    VkExtent2D getExtent() const;

    const std::vector<VkImage>& getImages() const;
    uint32_t getImageCount() const;

    VkResult acquireNextImage(
        VkSemaphore signalSemaphore,
        uint32_t& imageIndex
    );

    VkResult acquireNextImage(
        VkSemaphore signalSemaphore,
        VkFence signalFence,
        uint32_t& imageIndex
    );

    // Creates a replacement and returns the retired old swapchain.
    // The returned handle must be destroyed later.
    VkSwapchainKHR recreate();

    // Destroys a previously retired swapchain.
    void destroyRetired(VkSwapchainKHR retiredSwapchain);

private:
    void create(VkSwapchainKHR oldSwapchain = VK_NULL_HANDLE);
    void cleanup();

    VkSurfaceFormatKHR chooseSurfaceFormat(
        const std::vector<VkSurfaceFormatKHR>& formats
    ) const;

    VkPresentModeKHR choosePresentMode(
        const std::vector<VkPresentModeKHR>& modes
    ) const;

    VkExtent2D chooseExtent(
        const VkSurfaceCapabilitiesKHR& capabilities
    ) const;

private:
    VulkanContext& context;
    VulkanWindow& window;

    VkSwapchainKHR swapchain = VK_NULL_HANDLE;

    VkFormat imageFormat = VK_FORMAT_UNDEFINED;
    VkColorSpaceKHR colorSpace =
        VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;

    VkExtent2D extent{};

    std::vector<VkImage> images;
};
