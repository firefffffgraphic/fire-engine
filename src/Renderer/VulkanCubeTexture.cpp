#include "VulkanCubeTexture.h"

#include "VulkanAllocator.h"
#include "VulkanContext.h"
#include "VulkanUploadContext.h"

#include <algorithm>
#include <stdexcept>
#include <string>

VulkanCubeTexture::VulkanCubeTexture(
    VulkanContext& context,
    uint32_t size,
    uint32_t mipLevels
)
    : context(context),
    size(size),
    mipLevels(mipLevels)
{
    if (size == 0 || mipLevels == 0)
    {
        throw std::invalid_argument(
            "Cubemap size and mip count must be non-zero."
        );
    }

    uint32_t maxMipLevels = 1;
    uint32_t dimension = size;

    while (dimension > 1)
    {
        dimension >>= 1;
        ++maxMipLevels;
    }

    if (mipLevels > maxMipLevels)
    {
        throw std::invalid_argument(
            "Cubemap mip count exceeds its dimensions."
        );
    }

    VkFormatProperties formatProperties{};

    vkGetPhysicalDeviceFormatProperties(
        context.getPhysicalDevice(),
        format,
        &formatProperties
    );

    const VkFormatFeatureFlags requiredFeatures =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
        VK_FORMAT_FEATURE_TRANSFER_DST_BIT;

    if ((formatProperties.optimalTilingFeatures & requiredFeatures)
        != requiredFeatures)
    {
        throw std::runtime_error(
            "RGBA16F cubemaps are not supported for sampled images "
            "and transfer destinations on this GPU."
        );
    }

    try
    {
        createImage();
        createImageView();
        createSampler();
    }
    catch (...)
    {
        VkDevice device = context.getDevice();
        VmaAllocator allocator = context.getAllocator().getHandle();

        if (imageView != VK_NULL_HANDLE)
            vkDestroyImageView(device, imageView, nullptr);

        if (image != VK_NULL_HANDLE && allocation != VK_NULL_HANDLE)
        {
            vmaDestroyImage(
                allocator,
                image,
                allocation
            );
        }

        imageView = VK_NULL_HANDLE;
        image = VK_NULL_HANDLE;
        allocation = VK_NULL_HANDLE;

        throw;
    }
}

VulkanCubeTexture::~VulkanCubeTexture()
{
    if (image == VK_NULL_HANDLE)
        return;

    const VkDevice device = context.getDevice();
    const VmaAllocator allocator = context.getAllocator().getHandle();

    const VkImage imageToDestroy = image;
    const VmaAllocation allocationToDestroy = allocation;
    const VkImageView viewToDestroy = imageView;
    const VkSampler samplerToDestroy = sampler.release();

    try
    {
        context.deferDeletion(
            lastUseTimelineValue,
            [device,
            allocator,
            imageToDestroy,
            allocationToDestroy,
            viewToDestroy,
            samplerToDestroy]()
            {
                if (samplerToDestroy != VK_NULL_HANDLE)
                {
                    vkDestroySampler(
                        device,
                        samplerToDestroy,
                        nullptr
                    );
                }

                if (viewToDestroy != VK_NULL_HANDLE)
                {
                    vkDestroyImageView(
                        device,
                        viewToDestroy,
                        nullptr
                    );
                }

                vmaDestroyImage(
                    allocator,
                    imageToDestroy,
                    allocationToDestroy
                );
            }
        );
    }
    catch (...)
    {
        vkDeviceWaitIdle(device);

        if (samplerToDestroy != VK_NULL_HANDLE)
        {
            vkDestroySampler(
                device,
                samplerToDestroy,
                nullptr
            );
        }

        if (viewToDestroy != VK_NULL_HANDLE)
        {
            vkDestroyImageView(
                device,
                viewToDestroy,
                nullptr
            );
        }

        vmaDestroyImage(
            allocator,
            imageToDestroy,
            allocationToDestroy
        );
    }

    image = VK_NULL_HANDLE;
    allocation = VK_NULL_HANDLE;
    imageView = VK_NULL_HANDLE;
}

void VulkanCubeTexture::createImage()
{
    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;

    imageInfo.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;

    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = format;
    imageInfo.extent = { size, size, 1 };

    imageInfo.mipLevels = mipLevels;
    imageInfo.arrayLayers = 6;

    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;

    imageInfo.usage =
        VK_IMAGE_USAGE_TRANSFER_DST_BIT |
        VK_IMAGE_USAGE_SAMPLED_BIT;

    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

    const VkResult result = vmaCreateImage(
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
            "Failed to create cubemap image. VkResult: " +
            std::to_string(result)
        );
    }
}

void VulkanCubeTexture::createImageView()
{
    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;

    viewInfo.image = image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
    viewInfo.format = format;

    viewInfo.subresourceRange.aspectMask =
        VK_IMAGE_ASPECT_COLOR_BIT;

    viewInfo.subresourceRange.baseMipLevel = 0;
    viewInfo.subresourceRange.levelCount = mipLevels;

    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount = 6;

    const VkResult result = vkCreateImageView(
        context.getDevice(),
        &viewInfo,
        nullptr,
        &imageView
    );

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to create cubemap image view. VkResult: " +
            std::to_string(result)
        );
    }
}

void VulkanCubeTexture::createSampler()
{
    VkSamplerCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;

    info.magFilter = VK_FILTER_LINEAR;
    info.minFilter = VK_FILTER_LINEAR;

    info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;

    info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;

    info.mipLodBias = 0.0f;

    // Anisotropy is unnecessary for these prefiltered environment maps.
    info.anisotropyEnable = VK_FALSE;
    info.maxAnisotropy = 1.0f;

    info.compareEnable = VK_FALSE;
    info.compareOp = VK_COMPARE_OP_ALWAYS;

    info.minLod = 0.0f;
    info.maxLod = static_cast<float>(mipLevels - 1);

    info.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
    info.unnormalizedCoordinates = VK_FALSE;

    sampler = VulkanSampler(context, info);
}

uint64_t VulkanCubeTexture::upload(
    VulkanUploadContext& uploadContext,
    const void* data,
    VkDeviceSize byteSize,
    const std::vector<VkDeviceSize>& mipOffsets,
    const std::vector<VkDeviceSize>& mipSizes
)
{
    if (uploaded)
    {
        throw std::runtime_error(
            "Cubemap has already been uploaded."
        );
    }

    if (!data || byteSize == 0)
    {
        throw std::invalid_argument(
            "Invalid cubemap payload."
        );
    }

    if (mipOffsets.size() != static_cast<size_t>(mipLevels) * 6 ||
        mipSizes.size() != static_cast<size_t>(mipLevels) * 6)
    {
        throw std::invalid_argument(
            "Cubemap payload must contain one offset and size "
            "for every face and mip."
        );
    }

    uploadContext.begin();

    uploadContext.uploadCubeImage(
        data,
        byteSize,
        image,
        { size, size, 1 },
        format,
        mipOffsets,
        mipSizes,
        VK_IMAGE_ASPECT_COLOR_BIT
    );

    const uint64_t uploadValue = uploadContext.submit();

    lastUseTimelineValue = uploadValue;
    uploaded = true;

    return uploadValue;
}

void VulkanCubeTexture::markUsed(uint64_t timelineValue)
{
    if (!uploaded)
    {
        throw std::runtime_error(
            "Cannot mark an unuploaded cubemap as used."
        );
    }

    lastUseTimelineValue = std::max(
        lastUseTimelineValue,
        timelineValue
    );
}