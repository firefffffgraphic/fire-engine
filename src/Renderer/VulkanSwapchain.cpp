
#include "VulkanSwapchain.h"

#include "VulkanContext.h"
#include "VulkanWindow.h"

#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

VulkanSwapchain::VulkanSwapchain(
    VulkanContext& context,
    VulkanWindow& window,
    bool vsync
)
    : context(context),
    window(window),
    vsync(vsync)
{
    create();
}

VulkanSwapchain::~VulkanSwapchain()
{
    cleanup();
}

void VulkanSwapchain::create(VkSwapchainKHR oldSwapchain)
{
    VkPhysicalDevice physicalDevice =
        context.getPhysicalDevice();

    VkDevice device = context.getDevice();
    VkSurfaceKHR surface = context.getSurface();

    // --------------------------------------------------
    // Surface capabilities
    // --------------------------------------------------

    VkSurfaceCapabilitiesKHR capabilities{};

    VkResult result =
        vkGetPhysicalDeviceSurfaceCapabilitiesKHR(
            physicalDevice,
            surface,
            &capabilities
        );

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to query surface capabilities."
        );
    }

    if (!(capabilities.supportedUsageFlags &
        VK_IMAGE_USAGE_TRANSFER_DST_BIT))
    {
        throw std::runtime_error(
            "Surface does not support transfer-destination swapchain images."
        );
    }

    // --------------------------------------------------
    // Surface formats
    // --------------------------------------------------

    uint32_t formatCount = 0;

    result = vkGetPhysicalDeviceSurfaceFormatsKHR(
        physicalDevice,
        surface,
        &formatCount,
        nullptr
    );

    if (result != VK_SUCCESS || formatCount == 0)
    {
        throw std::runtime_error(
            "Failed to query surface formats."
        );
    }

    std::vector<VkSurfaceFormatKHR> formats(formatCount);

    result = vkGetPhysicalDeviceSurfaceFormatsKHR(
        physicalDevice,
        surface,
        &formatCount,
        formats.data()
    );

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to retrieve surface formats."
        );
    }

    formats.resize(formatCount);

    VkSurfaceFormatKHR surfaceFormat =
        chooseSurfaceFormat(formats);

    // --------------------------------------------------
    // Present modes
    // --------------------------------------------------

    uint32_t presentModeCount = 0;

    result = vkGetPhysicalDeviceSurfacePresentModesKHR(
        physicalDevice,
        surface,
        &presentModeCount,
        nullptr
    );

    if (result != VK_SUCCESS || presentModeCount == 0)
    {
        throw std::runtime_error(
            "Failed to query presentation modes."
        );
    }

    std::vector<VkPresentModeKHR> presentModes(
        presentModeCount
    );

    result = vkGetPhysicalDeviceSurfacePresentModesKHR(
        physicalDevice,
        surface,
        &presentModeCount,
        presentModes.data()
    );

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to retrieve presentation modes."
        );
    }

    presentModes.resize(presentModeCount);

    VkPresentModeKHR presentMode =
        choosePresentMode(presentModes);

    // --------------------------------------------------
    // Swapchain extent
    // --------------------------------------------------

    VkExtent2D newExtent = chooseExtent(capabilities);

    if (newExtent.width == 0 || newExtent.height == 0)
    {
        throw std::runtime_error(
            "Cannot create swapchain with zero extent."
        );
    }

    // --------------------------------------------------
    // Image count
    // --------------------------------------------------

    uint32_t imageCount = capabilities.minImageCount + 1;

    if (capabilities.maxImageCount > 0 &&
        imageCount > capabilities.maxImageCount)
    {
        imageCount = capabilities.maxImageCount;
    }

    // --------------------------------------------------
    // Queue sharing mode
    // --------------------------------------------------

    uint32_t queueFamilyIndices[] =
    {
        context.getGraphicsQueueFamily(),
        context.getPresentQueueFamily()
    };

    VkSharingMode sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    uint32_t queueFamilyIndexCount = 0;
    const uint32_t* pQueueFamilyIndices = nullptr;

    if (queueFamilyIndices[0] != queueFamilyIndices[1])
    {
        sharingMode = VK_SHARING_MODE_CONCURRENT;
        queueFamilyIndexCount = 2;
        pQueueFamilyIndices = queueFamilyIndices;
    }

    // --------------------------------------------------
    // Composite alpha
    // --------------------------------------------------

    VkCompositeAlphaFlagBitsKHR compositeAlpha =
        VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;

    if (!(capabilities.supportedCompositeAlpha & compositeAlpha))
    {
        const VkCompositeAlphaFlagBitsKHR options[] =
        {
            VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
            VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR,
            VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR
        };

        bool found = false;

        for (VkCompositeAlphaFlagBitsKHR option : options)
        {
            if (capabilities.supportedCompositeAlpha & option)
            {
                compositeAlpha = option;
                found = true;
                break;
            }
        }

        if (!found)
        {
            throw std::runtime_error(
                "No supported composite alpha mode."
            );
        }
    }

    // --------------------------------------------------
    // Create new swapchain
    // --------------------------------------------------

    VkSwapchainKHR newSwapchain = VK_NULL_HANDLE;

    VkSwapchainCreateInfoKHR createInfo{};

    createInfo.sType =
        VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;

    createInfo.surface = surface;
    createInfo.minImageCount = imageCount;
    createInfo.imageFormat = surfaceFormat.format;
    createInfo.imageColorSpace = surfaceFormat.colorSpace;
    createInfo.imageExtent = newExtent;
    createInfo.imageArrayLayers = 1;
    createInfo.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    createInfo.imageSharingMode = sharingMode;
    createInfo.queueFamilyIndexCount = queueFamilyIndexCount;
    createInfo.pQueueFamilyIndices = pQueueFamilyIndices;
    createInfo.preTransform = capabilities.currentTransform;
    createInfo.compositeAlpha = compositeAlpha;
    createInfo.presentMode = presentMode;
    createInfo.clipped = VK_TRUE;
    createInfo.oldSwapchain = oldSwapchain;

    result = vkCreateSwapchainKHR(
        device,
        &createInfo,
        nullptr,
        &newSwapchain
    );

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to create swapchain. VkResult: " +
            std::to_string(result)
        );
    }

    // --------------------------------------------------
    // Retrieve new swapchain images
    // --------------------------------------------------

    uint32_t actualImageCount = 0;

    result = vkGetSwapchainImagesKHR(
        device,
        newSwapchain,
        &actualImageCount,
        nullptr
    );

    if (result != VK_SUCCESS || actualImageCount == 0)
    {
        vkDestroySwapchainKHR(
            device,
            newSwapchain,
            nullptr
        );

        throw std::runtime_error(
            "Failed to query new swapchain images."
        );
    }

    std::vector<VkImage> newImages(actualImageCount);

    result = vkGetSwapchainImagesKHR(
        device,
        newSwapchain,
        &actualImageCount,
        newImages.data()
    );

    if (result != VK_SUCCESS)
    {
        vkDestroySwapchainKHR(
            device,
            newSwapchain,
            nullptr
        );

        throw std::runtime_error(
            "Failed to retrieve new swapchain images."
        );
    }

    newImages.resize(actualImageCount);

    // --------------------------------------------------
    // Commit new swapchain
    // --------------------------------------------------

    swapchain = newSwapchain;
    images = std::move(newImages);

    imageFormat = surfaceFormat.format;
    colorSpace = surfaceFormat.colorSpace;
    extent = newExtent;

    std::cout << "Vulkan swapchain created: "
        << extent.width << "x" << extent.height
        << ", images: " << images.size()
        << '\n';
}

void VulkanSwapchain::cleanup()
{
    if (swapchain != VK_NULL_HANDLE)
    {
        vkDestroySwapchainKHR(
            context.getDevice(),
            swapchain,
            nullptr
        );

        swapchain = VK_NULL_HANDLE;
    }

    images.clear();
}

VkSwapchainKHR VulkanSwapchain::recreate()
{
    if (swapchain == VK_NULL_HANDLE)
    {
        create();
        return VK_NULL_HANDLE;
    }

    VkSwapchainKHR oldSwapchain = swapchain;

    // Create the replacement using the old swapchain.
    // Successful creation retires the old swapchain.
    create(oldSwapchain);

    // Do NOT destroy the old swapchain here.
    // The presenter must wait for presentation completion
    // before calling destroyRetired().
    return oldSwapchain;
}

void VulkanSwapchain::destroyRetired(
    VkSwapchainKHR retiredSwapchain
)
{
    if (retiredSwapchain == VK_NULL_HANDLE)
        return;

    if (retiredSwapchain == swapchain)
    {
        throw std::runtime_error(
            "Cannot destroy the active swapchain as a retired swapchain."
        );
    }

    vkDestroySwapchainKHR(
        context.getDevice(),
        retiredSwapchain,
        nullptr
    );
}

VkSurfaceFormatKHR VulkanSwapchain::chooseSurfaceFormat(
    const std::vector<VkSurfaceFormatKHR>& formats
) const
{
    // Prefer the same format as our offscreen render target.
    for (const auto& format : formats)
    {
        if (format.format == VK_FORMAT_R8G8B8A8_UNORM &&
            format.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)
        {
            return format;
        }
    }

    // Common alternative.
    for (const auto& format : formats)
    {
        if (format.format == VK_FORMAT_B8G8R8A8_UNORM &&
            format.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)
        {
            return format;
        }
    }

    return formats.front();
}

VkPresentModeKHR VulkanSwapchain::choosePresentMode(
    const std::vector<VkPresentModeKHR>& modes
) const
{
    if (vsync)
    {
        std::cout << "Present mode: FIFO (VSync ON)\n";
        return VK_PRESENT_MODE_FIFO_KHR;
    }

    for (VkPresentModeKHR mode : modes)
    {
        if (mode == VK_PRESENT_MODE_IMMEDIATE_KHR)
        {
            std::cout << "Present mode: IMMEDIATE (VSync OFF)\n";
            return mode;
        }
    }

    std::cout << "Present mode: FIFO (VSync fallback)\n";
    return VK_PRESENT_MODE_FIFO_KHR;
}

//VkPresentModeKHR VulkanSwapchain::choosePresentMode(
//    const std::vector<VkPresentModeKHR>& modes
//) const
//{
//    // FIFO is guaranteed and provides VSync.
//    for (VkPresentModeKHR mode : modes)
//    {
//        if (mode == VK_PRESENT_MODE_FIFO_KHR)
//        {
//            return mode;
//        }
//    }
//
//    throw std::runtime_error(
//        "FIFO presentation mode is unavailable."
//    );
//}

VkExtent2D VulkanSwapchain::chooseExtent(
    const VkSurfaceCapabilitiesKHR& capabilities
) const
{
    if (capabilities.currentExtent.width !=
        std::numeric_limits<uint32_t>::max())
    {
        return capabilities.currentExtent;
    }

    int width = 0;
    int height = 0;

    window.getFramebufferSize(width, height);

    VkExtent2D actualExtent{};

    actualExtent.width = std::clamp(
        static_cast<uint32_t>(std::max(width, 0)),
        capabilities.minImageExtent.width,
        capabilities.maxImageExtent.width
    );

    actualExtent.height = std::clamp(
        static_cast<uint32_t>(std::max(height, 0)),
        capabilities.minImageExtent.height,
        capabilities.maxImageExtent.height
    );

    return actualExtent;
}

VkSwapchainKHR VulkanSwapchain::getHandle() const
{
    return swapchain;
}

VkFormat VulkanSwapchain::getFormat() const
{
    return imageFormat;
}

VkColorSpaceKHR VulkanSwapchain::getColorSpace() const
{
    return colorSpace;
}

VkExtent2D VulkanSwapchain::getExtent() const
{
    return extent;
}

const std::vector<VkImage>& VulkanSwapchain::getImages() const
{
    return images;
}

uint32_t VulkanSwapchain::getImageCount() const
{
    return static_cast<uint32_t>(images.size());
}

VkResult VulkanSwapchain::acquireNextImage(
    VkSemaphore signalSemaphore,
    uint32_t& imageIndex
)
{
    return acquireNextImage(
        signalSemaphore,
        VK_NULL_HANDLE,
        imageIndex
    );
}

VkResult VulkanSwapchain::acquireNextImage(
    VkSemaphore signalSemaphore,
    VkFence signalFence,
    uint32_t& imageIndex
)
{
    return vkAcquireNextImageKHR(
        context.getDevice(),
        swapchain,
        UINT64_MAX,
        signalSemaphore,
        signalFence,
        &imageIndex
    );
}
