
#include "VulkanRenderTarget.h"
#include "VulkanContext.h"
#include "VulkanAllocator.h"

#include <stdexcept>
#include <iostream>
#include <array>

// --------------------------------------------------
// Constructor / Destructor
// --------------------------------------------------

VulkanRenderTarget::VulkanRenderTarget(
    VulkanContext& context,
    uint32_t width,
    uint32_t height
)
    : context(context),
    width(width),
    height(height)
{
    if (width == 0 || height == 0)
    {
        throw std::invalid_argument(
            "Render target dimensions cannot be zero!"
        );
    }

    try
    {
        initialize();
    }
    catch (...)
    {
        cleanup();
        throw;
    }
}

VulkanRenderTarget::~VulkanRenderTarget()
{
    cleanup();
}


// --------------------------------------------------
// Initialization
// --------------------------------------------------

void VulkanRenderTarget::initialize()
{
    depthFormat = findDepthFormat();

    if (depthFormat == VK_FORMAT_UNDEFINED)
    {
        throw std::runtime_error(
            "No supported depth format found!"
        );
    }

    // Create color image.

    createImage(
        colorFormat,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        colorImage,
        colorAllocation,
        colorImageView
    );

    // Create depth image.

    createImage(
        depthFormat,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT,
        depthImage,
        depthAllocation,
        depthImageView
    );

    std::cout << "VulkanRenderTarget created: "
        << width << "x" << height << '\n';
}


// --------------------------------------------------
// Image Creation
// --------------------------------------------------

void VulkanRenderTarget::createImage(
    VkFormat format,
    VkImageUsageFlags usage,
    VkImageAspectFlags aspect,
    VkImage& image,
    VmaAllocation& allocation,
    VkImageView& imageView
)
{
    VkDevice device = context.getDevice();

    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;

    imageInfo.imageType = VK_IMAGE_TYPE_2D;

    imageInfo.extent.width = width;
    imageInfo.extent.height = height;
    imageInfo.extent.depth = 1;

    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;

    imageInfo.format = format;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;

    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    imageInfo.usage = usage;

    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;

    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    imageInfo.flags = 0;

    // Let VMA handle image memory allocation and binding.

    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.usage = VMA_MEMORY_USAGE_AUTO;
    allocationInfo.preferredFlags =
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    VkResult result = vmaCreateImage(
        context.getAllocator().getHandle(),
        &imageInfo,
        &allocationInfo,
        &image,
        &allocation,
        nullptr
    );

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to create render target image. VkResult: " +
            std::to_string(result)
        );
    }

    // Create image view.

    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;

    viewInfo.image = image;

    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = format;

    viewInfo.subresourceRange.aspectMask = aspect;
    viewInfo.subresourceRange.baseMipLevel = 0;
    viewInfo.subresourceRange.levelCount = 1;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount = 1;

    result = vkCreateImageView(
        device,
        &viewInfo,
        nullptr,
        &imageView
    );

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to create render target image view. VkResult: " +
            std::to_string(result)
        );
    }
}


// --------------------------------------------------
// Depth Format Selection
// --------------------------------------------------

VkFormat VulkanRenderTarget::findDepthFormat() const
{
    const std::array<VkFormat, 3> candidates =
    {
        VK_FORMAT_D32_SFLOAT,
        VK_FORMAT_D32_SFLOAT_S8_UINT,
        VK_FORMAT_D24_UNORM_S8_UINT
    };

    for (VkFormat format : candidates)
    {
        VkFormatProperties properties{};

        vkGetPhysicalDeviceFormatProperties(
            context.getPhysicalDevice(),
            format,
            &properties
        );

        if (properties.optimalTilingFeatures &
            VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)
        {
            return format;
        }
    }

    return VK_FORMAT_UNDEFINED;
}


// --------------------------------------------------
// Cleanup
// --------------------------------------------------

void VulkanRenderTarget::cleanup()
{
    VkDevice device = context.getDevice();

    if (device == VK_NULL_HANDLE)
        return;

    VmaAllocator allocator =
        context.getAllocator().getHandle();

    // Image views must be destroyed before their images.

    if (colorImageView != VK_NULL_HANDLE)
    {
        vkDestroyImageView(
            device,
            colorImageView,
            nullptr
        );

        colorImageView = VK_NULL_HANDLE;
    }

    if (depthImageView != VK_NULL_HANDLE)
    {
        vkDestroyImageView(
            device,
            depthImageView,
            nullptr
        );

        depthImageView = VK_NULL_HANDLE;
    }

    // VMA destroys the image and releases its allocation.

    if (colorImage != VK_NULL_HANDLE)
    {
        vmaDestroyImage(
            allocator,
            colorImage,
            colorAllocation
        );

        colorImage = VK_NULL_HANDLE;
        colorAllocation = VK_NULL_HANDLE;
    }

    if (depthImage != VK_NULL_HANDLE)
    {
        vmaDestroyImage(
            allocator,
            depthImage,
            depthAllocation
        );

        depthImage = VK_NULL_HANDLE;
        depthAllocation = VK_NULL_HANDLE;
    }
    initialized = false;
}


// --------------------------------------------------
// Getters
// --------------------------------------------------

VkImage VulkanRenderTarget::getColorImage() const
{
    return colorImage;
}

VkImageView VulkanRenderTarget::getColorImageView() const
{
    return colorImageView;
}

VkImage VulkanRenderTarget::getDepthImage() const
{
    return depthImage;
}

VkImageView VulkanRenderTarget::getDepthImageView() const
{
    return depthImageView;
}

VkFormat VulkanRenderTarget::getColorFormat() const
{
    return colorFormat;
}

VkFormat VulkanRenderTarget::getDepthFormat() const
{
    return depthFormat;
}

VkExtent2D VulkanRenderTarget::getExtent() const
{
    return { width, height };
}

bool VulkanRenderTarget::hasBeenInitialized() const
{
    return initialized;
}

void VulkanRenderTarget::markInitialized()
{
    initialized = true;
}

void VulkanRenderTarget::resize(uint32_t newWidth, uint32_t newHeight)
{
    if (newWidth == 0 || newHeight == 0)
    {
        throw std::invalid_argument(
            "Render target dimensions cannot be zero."
        );
    }

    if (width == newWidth && height == newHeight)
        return;

    // The caller must ensure GPU work using this target has completed.
    cleanup();

    width = newWidth;
    height = newHeight;

    try
    {
        initialize();
    }
    catch (...)
    {
        cleanup();
        throw;
    }
}