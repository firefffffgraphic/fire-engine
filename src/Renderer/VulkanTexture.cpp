#include "VulkanTexture.h"

#include "VulkanAllocator.h"
#include "VulkanContext.h"
#include "VulkanDescriptors.h"
#include "VulkanUploadContext.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

uint32_t VulkanTexture::calculateMipLevels(
    uint32_t width,
    uint32_t height
)
{
    uint32_t levels = 1;
    uint32_t dimension = width > height ? width : height;

    while (dimension > 1)
    {
        dimension >>= 1;
        ++levels;
    }

    return levels;
}

VulkanTexture::VulkanTexture(
    VulkanContext& context,
    VulkanDescriptors& descriptors,
    uint32_t width,
    uint32_t height,
    TextureFiltering filtering,
    TextureColorSpace colorSpace
)
    : context(context),
    descriptors(descriptors),
    width(width),
    height(height),
    mipLevels(calculateMipLevels(width, height)),
    format(
        colorSpace == TextureColorSpace::SRGB
        ? VK_FORMAT_R8G8B8A8_SRGB
        : VK_FORMAT_R8G8B8A8_UNORM
    )
{
    if (width == 0 || height == 0)
        throw std::invalid_argument(
            "Texture dimensions cannot be zero."
        );

    if (static_cast<uint64_t>(width) * height >
        std::numeric_limits<VkDeviceSize>::max() / 4)
    {
        throw std::overflow_error(
            "Texture byte size overflow."
        );
    }

    try
    {
        createImage();
        createImageView();
        createSampler(filtering);
    }
    catch (...)
    {
        VkDevice device = context.getDevice();
        VmaAllocator allocator = context.getAllocator().getHandle();

        if (imageView != VK_NULL_HANDLE)
            vkDestroyImageView(device, imageView, nullptr);

        if (image != VK_NULL_HANDLE && allocation != VK_NULL_HANDLE)
            vmaDestroyImage(allocator, image, allocation);

        imageView = VK_NULL_HANDLE;
        image = VK_NULL_HANDLE;
        allocation = VK_NULL_HANDLE;

        throw;
    }
}

VulkanTexture::VulkanTexture(
    VulkanContext& context,
    VulkanDescriptors& descriptors,
    uint32_t width,
    uint32_t height,
    VkFormat format,
    uint32_t mipLevels,
    TextureFiltering filtering
)
    : context(context),
    descriptors(descriptors),
    width(width),
    height(height),
    mipLevels(mipLevels),
    format(format)
{
    if (width == 0 || height == 0 || mipLevels == 0)
        throw std::invalid_argument("Compressed texture dimensions and mip count must be non-zero.");

    if (format != VK_FORMAT_BC5_UNORM_BLOCK &&
        format != VK_FORMAT_BC7_UNORM_BLOCK &&
        format != VK_FORMAT_BC7_SRGB_BLOCK &&
        format != VK_FORMAT_R16G16_SFLOAT)
        throw std::invalid_argument("Unsupported explicit texture format.");

    uint32_t maxMipLevels = calculateMipLevels(width, height);
    if (mipLevels > maxMipLevels)
        throw std::invalid_argument("Compressed texture mip count exceeds its dimensions.");

    VkFormatProperties formatProperties{};
    vkGetPhysicalDeviceFormatProperties(
        context.getPhysicalDevice(),
        format,
        &formatProperties
    );
    if ((formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) == 0)
        throw std::runtime_error("The selected BC texture format is not supported for sampled images on this GPU.");

    try
    {
        createImage();
        createImageView();
        createSampler(filtering);
    }
    catch (...)
    {
        VkDevice device = context.getDevice();
        VmaAllocator allocator = context.getAllocator().getHandle();
        if (imageView != VK_NULL_HANDLE)
            vkDestroyImageView(device, imageView, nullptr);
        if (image != VK_NULL_HANDLE && allocation != VK_NULL_HANDLE)
            vmaDestroyImage(allocator, image, allocation);
        imageView = VK_NULL_HANDLE;
        image = VK_NULL_HANDLE;
        allocation = VK_NULL_HANDLE;
        throw;
    }
}

VulkanTexture::~VulkanTexture()
{
    if (descriptorIndex != UINT32_MAX)
    {
        try
        {
            descriptors.removeTexture(
                descriptorIndex,
                lastUseTimelineValue
            );
        }
        catch (...)
        {
            vkDeviceWaitIdle(context.getDevice());
        }
    }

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
            [device, allocator,
            imageToDestroy,
            allocationToDestroy,
            viewToDestroy,
            samplerToDestroy]()
            {
                if (samplerToDestroy != VK_NULL_HANDLE)
                    vkDestroySampler(
                        device,
                        samplerToDestroy,
                        nullptr
                    );

                if (viewToDestroy != VK_NULL_HANDLE)
                    vkDestroyImageView(
                        device,
                        viewToDestroy,
                        nullptr
                    );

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
            vkDestroySampler(device, samplerToDestroy, nullptr);

        if (viewToDestroy != VK_NULL_HANDLE)
            vkDestroyImageView(device, viewToDestroy, nullptr);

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

void VulkanTexture::createImage()
{
    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = format;
    imageInfo.extent = { width, height, 1 };

    imageInfo.mipLevels = mipLevels;
    imageInfo.arrayLayers = 1;

    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;

    imageInfo.usage =
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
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
            "Failed to create texture image. VkResult: " +
            std::to_string(result)
        );
    }
}

void VulkanTexture::createImageView()
{
    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = format;

    viewInfo.subresourceRange.aspectMask =
        VK_IMAGE_ASPECT_COLOR_BIT;

    viewInfo.subresourceRange.baseMipLevel = 0;
    viewInfo.subresourceRange.levelCount = mipLevels;

    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount = 1;

    const VkResult result = vkCreateImageView(
        context.getDevice(),
        &viewInfo,
        nullptr,
        &imageView
    );

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to create texture image view. VkResult: " +
            std::to_string(result)
        );
    }
}

void VulkanTexture::createSampler(TextureFiltering filtering)
{
    VkSamplerCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;

    switch (filtering)
    {
    case TextureFiltering::Nearest:
        info.magFilter = VK_FILTER_NEAREST;
        info.minFilter = VK_FILTER_NEAREST;
        info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        break;

    case TextureFiltering::Linear:
        info.magFilter = VK_FILTER_LINEAR;
        info.minFilter = VK_FILTER_LINEAR;
        info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        break;

    default:
        throw std::invalid_argument(
            "Unsupported texture filtering mode."
        );
    }

    info.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    info.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    info.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;

    info.mipLodBias = 0.0f;

    VkPhysicalDeviceProperties properties{};

    vkGetPhysicalDeviceProperties(
        context.getPhysicalDevice(),
        &properties
    );

    info.anisotropyEnable = VK_TRUE;
    info.maxAnisotropy = std::min(
        16.0f,
        properties.limits.maxSamplerAnisotropy
    );

    info.compareEnable = VK_FALSE;
    info.compareOp = VK_COMPARE_OP_ALWAYS;

    info.minLod = 0.0f;
    info.maxLod = static_cast<float>(mipLevels - 1);

    info.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;
    info.unnormalizedCoordinates = VK_FALSE;

    sampler = VulkanSampler(context, info);
}

uint64_t VulkanTexture::upload(
    VulkanUploadContext& uploadContext,
    const void* rgba8Pixels,
    VkDeviceSize byteSize
)
{
    if (uploaded)
    {
        throw std::runtime_error(
            "Texture has already been uploaded."
        );
    }

    const VkDeviceSize expectedSize =
        static_cast<VkDeviceSize>(width) * height * 4;

    if (!rgba8Pixels || byteSize != expectedSize)
    {
        throw std::invalid_argument(
            "RGBA8 texture data size must equal width * height * 4."
        );
    }

    uploadContext.begin();

    uploadContext.uploadImage(
        rgba8Pixels,
        byteSize,
        image,
        { width, height, 1 },
        mipLevels,
        VK_IMAGE_ASPECT_COLOR_BIT
    );

    const uint64_t uploadValue = uploadContext.submit();

    lastUseTimelineValue = uploadValue;

    descriptorIndex = descriptors.addTexture(
        imageView,
        sampler.getHandle()
    );

    uploaded = true;

    return uploadValue;
}

uint64_t VulkanTexture::uploadCompressed(
    VulkanUploadContext& uploadContext,
    const void* compressedData,
    VkDeviceSize byteSize,
    const std::vector<VkDeviceSize>& mipOffsets,
    const std::vector<VkDeviceSize>& mipSizes
)
{
    if (uploaded)
        throw std::runtime_error("Texture has already been uploaded.");
    if (format != VK_FORMAT_BC5_UNORM_BLOCK &&
        format != VK_FORMAT_BC7_UNORM_BLOCK &&
        format != VK_FORMAT_BC7_SRGB_BLOCK)
        throw std::runtime_error("uploadCompressed requires a BC5 or BC7 texture format.");
    if (!compressedData || byteSize == 0 ||
        mipOffsets.size() != mipLevels || mipSizes.size() != mipLevels)
        throw std::invalid_argument("Invalid compressed texture payload or mip layout.");

    uploadContext.begin();
    uploadContext.uploadCompressedImage(
        compressedData,
        byteSize,
        image,
        { width, height, 1 },
        format,
        mipOffsets,
        mipSizes,
        VK_IMAGE_ASPECT_COLOR_BIT
    );
    const uint64_t uploadValue = uploadContext.submit();
    lastUseTimelineValue = uploadValue;
    descriptorIndex = descriptors.addTexture(imageView, sampler.getHandle());
    uploaded = true;
    return uploadValue;
}

uint64_t VulkanTexture::uploadUncompressed(
    VulkanUploadContext& uploadContext,
    const void* data,
    VkDeviceSize byteSize,
    const std::vector<VkDeviceSize>& mipOffsets,
    const std::vector<VkDeviceSize>& mipSizes
)
{
    if (uploaded)
        throw std::runtime_error(
            "Texture has already been uploaded."
        );

    if (format != VK_FORMAT_R16G16_SFLOAT)
        throw std::runtime_error(
            "uploadUncompressed currently requires RG16F."
        );

    if (!data || byteSize == 0 ||
        mipOffsets.size() != mipLevels ||
        mipSizes.size() != mipLevels)
    {
        throw std::invalid_argument(
            "Invalid RG16F texture payload or mip layout."
        );
    }

    uploadContext.begin();

    uploadContext.uploadUncompressedImage(
        data,
        byteSize,
        image,
        { width, height, 1 },
        format,
        mipOffsets,
        mipSizes,
        VK_IMAGE_ASPECT_COLOR_BIT
    );

    const uint64_t uploadValue = uploadContext.submit();

    lastUseTimelineValue = uploadValue;

    descriptorIndex = descriptors.addTexture(
        imageView,
        sampler.getHandle()
    );

    uploaded = true;

    return uploadValue;
}

void VulkanTexture::markUsed(uint64_t timelineValue)
{
    if (!uploaded)
    {
        throw std::runtime_error(
            "Cannot mark an unuploaded texture as used."
        );
    }

    if (timelineValue > lastUseTimelineValue)
        lastUseTimelineValue = timelineValue;
}
