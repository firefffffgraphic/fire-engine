#include "VulkanUploadContext.h"

#include "VulkanContext.h"
#include "VulkanQueue.h"
#include "VulkanCommandPool.h"
#include "VulkanCommandBuffer.h"
#include "VulkanBuffer.h"

#include <algorithm>
#include <stdexcept>
#include <string>

VulkanUploadContext::VulkanUploadContext(
    VulkanContext& context,
    VulkanQueue& queue,
    uint32_t framesInFlight
)
    : context(context),
    queue(queue)
{
    if (framesInFlight == 0)
    {
        throw std::invalid_argument(
            "VulkanUploadContext requires at least one upload slot."
        );
    }

    slots.resize(framesInFlight);

    for (auto& slot : slots)
    {
        slot.commandPool =
            std::make_unique<VulkanCommandPool>(context);

        slot.commandBuffer =
            std::make_unique<VulkanCommandBuffer>(
                context,
                *slot.commandPool
            );
    }
}

VulkanUploadContext::~VulkanUploadContext()
{
    uint64_t latestValue = 0;

    for (const auto& slot : slots)
    {
        if (slot.retireValue > latestValue)
            latestValue = slot.retireValue;
    }

    if (latestValue != 0)
    {
        try
        {
            queue.waitForValue(latestValue);
        }
        catch (...)
        {
            vkDeviceWaitIdle(context.getDevice());
        }
    }
}

void VulkanUploadContext::begin()
{
    if (recording)
    {
        throw std::runtime_error(
            "Upload context is already recording."
        );
    }

    UploadSlot& slot = slots[currentSlot];

    if (slot.retireValue != 0)
        queue.waitForValue(slot.retireValue);

    // Previous GPU work using these staging buffers has completed.
    slot.stagingBuffers.clear();
    slot.destinationBuffers.clear();

    slot.retireValue = 0;

    slot.commandBuffer->reset();

    slot.commandBuffer->begin(
        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    );

    recording = true;
}

void VulkanUploadContext::upload(
    const void* data,
    VkDeviceSize size,
    VulkanBuffer& destination,
    VkDeviceSize destinationOffset
)
{
    if (!recording)
    {
        throw std::runtime_error(
            "Call VulkanUploadContext::begin() before uploading."
        );
    }

    if (data == nullptr)
    {
        throw std::invalid_argument(
            "Upload source data cannot be null."
        );
    }

    if (size == 0)
    {
        throw std::invalid_argument(
            "Upload size cannot be zero."
        );
    }

    UploadSlot& slot = slots[currentSlot];

    auto stagingBuffer = std::make_unique<VulkanBuffer>(
        context,
        size,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
    );

    stagingBuffer->write(data, size);

    stagingBuffer->copyTo(
        *slot.commandBuffer,
        destination,
        size,
        0,
        destinationOffset
    );

    slot.stagingBuffers.push_back(std::move(stagingBuffer));
    slot.destinationBuffers.push_back(&destination);
}

void VulkanUploadContext::uploadImage(
    const void* data,
    VkDeviceSize size,
    VkImage destination,
    VkExtent3D extent,
    uint32_t mipLevels,
    VkImageAspectFlags aspect
)
{
    if (!recording)
    {
        throw std::runtime_error(
            "Call VulkanUploadContext::begin() before uploading an image."
        );
    }

    if (!data ||
        size == 0 ||
        destination == VK_NULL_HANDLE ||
        extent.width == 0 ||
        extent.height == 0 ||
        extent.depth != 1 ||
        mipLevels == 0)
    {
        throw std::invalid_argument(
            "Invalid image upload arguments."
        );
    }

    UploadSlot& slot = slots[currentSlot];

    // Verify that this format supports image blitting.
    VkFormatProperties formatProperties{};

    vkGetPhysicalDeviceFormatProperties(
        context.getPhysicalDevice(),
        VK_FORMAT_R8G8B8A8_UNORM,
        &formatProperties
    );

    const VkFormatFeatureFlags features =
        formatProperties.optimalTilingFeatures;

    const VkFormatFeatureFlags requiredFeatures =
        VK_FORMAT_FEATURE_BLIT_SRC_BIT |
        VK_FORMAT_FEATURE_BLIT_DST_BIT;

    if ((features & requiredFeatures) != requiredFeatures)
    {
        throw std::runtime_error(
            "RGBA8 format does not support the blit operations "
            "required for GPU mipmap generation."
        );
    }

    // Prefer linear filtering for mip generation when supported.
    // Nearest blitting is the fallback.
    const bool supportsLinearBlit =
        (features &
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;

    const VkFilter blitFilter = supportsLinearBlit
        ? VK_FILTER_LINEAR
        : VK_FILTER_NEAREST;

    auto stagingBuffer = std::make_unique<VulkanBuffer>(
        context,
        size,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
    );

    stagingBuffer->write(data, size);

    VkCommandBuffer cmd = slot.commandBuffer->getHandle();

    // --------------------------------------------------
    // Transition all mip levels to transfer destination.
    // --------------------------------------------------

    VkImageMemoryBarrier initialBarrier{};
    initialBarrier.sType =
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;

    initialBarrier.srcAccessMask = 0;
    initialBarrier.dstAccessMask =
        VK_ACCESS_TRANSFER_WRITE_BIT;

    initialBarrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    initialBarrier.newLayout =
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

    initialBarrier.srcQueueFamilyIndex =
        VK_QUEUE_FAMILY_IGNORED;

    initialBarrier.dstQueueFamilyIndex =
        VK_QUEUE_FAMILY_IGNORED;

    initialBarrier.image = destination;

    initialBarrier.subresourceRange.aspectMask = aspect;
    initialBarrier.subresourceRange.baseMipLevel = 0;
    initialBarrier.subresourceRange.levelCount = mipLevels;
    initialBarrier.subresourceRange.baseArrayLayer = 0;
    initialBarrier.subresourceRange.layerCount = 1;

    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0,
        0, nullptr,
        0, nullptr,
        1, &initialBarrier
    );

    // --------------------------------------------------
    // Copy the original image into mip level zero.
    // --------------------------------------------------

    VkBufferImageCopy copyRegion{};
    copyRegion.bufferOffset = 0;
    copyRegion.bufferRowLength = 0;
    copyRegion.bufferImageHeight = 0;

    copyRegion.imageSubresource.aspectMask = aspect;
    copyRegion.imageSubresource.mipLevel = 0;
    copyRegion.imageSubresource.baseArrayLayer = 0;
    copyRegion.imageSubresource.layerCount = 1;

    copyRegion.imageOffset = { 0, 0, 0 };
    copyRegion.imageExtent = extent;

    vkCmdCopyBufferToImage(
        cmd,
        stagingBuffer->getHandle(),
        destination,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        1,
        &copyRegion
    );

    // --------------------------------------------------
    // Generate mip levels.
    // --------------------------------------------------

    int32_t mipWidth = static_cast<int32_t>(extent.width);
    int32_t mipHeight = static_cast<int32_t>(extent.height);

    for (uint32_t mip = 1; mip < mipLevels; ++mip)
    {
        // The previous level becomes the source of the blit.
        VkImageMemoryBarrier toSource{};
        toSource.sType =
            VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;

        toSource.srcAccessMask =
            VK_ACCESS_TRANSFER_WRITE_BIT;

        toSource.dstAccessMask =
            VK_ACCESS_TRANSFER_READ_BIT;

        toSource.oldLayout =
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

        toSource.newLayout =
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

        toSource.srcQueueFamilyIndex =
            VK_QUEUE_FAMILY_IGNORED;

        toSource.dstQueueFamilyIndex =
            VK_QUEUE_FAMILY_IGNORED;

        toSource.image = destination;

        toSource.subresourceRange.aspectMask = aspect;
        toSource.subresourceRange.baseMipLevel = mip - 1;
        toSource.subresourceRange.levelCount = 1;
        toSource.subresourceRange.baseArrayLayer = 0;
        toSource.subresourceRange.layerCount = 1;

        vkCmdPipelineBarrier(
            cmd,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            0,
            0, nullptr,
            0, nullptr,
            1, &toSource
        );

        const int32_t nextWidth =
            std::max(1, mipWidth / 2);

        const int32_t nextHeight =
            std::max(1, mipHeight / 2);

        VkImageBlit blit{};
        blit.srcSubresource.aspectMask = aspect;
        blit.srcSubresource.mipLevel = mip - 1;
        blit.srcSubresource.baseArrayLayer = 0;
        blit.srcSubresource.layerCount = 1;

        blit.srcOffsets[0] = { 0, 0, 0 };
        blit.srcOffsets[1] = {
            mipWidth,
            mipHeight,
            1
        };

        blit.dstSubresource.aspectMask = aspect;
        blit.dstSubresource.mipLevel = mip;
        blit.dstSubresource.baseArrayLayer = 0;
        blit.dstSubresource.layerCount = 1;

        blit.dstOffsets[0] = { 0, 0, 0 };
        blit.dstOffsets[1] = {
            nextWidth,
            nextHeight,
            1
        };

        vkCmdBlitImage(
            cmd,
            destination,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            destination,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1,
            &blit,
            blitFilter
        );

        // The previous mip is finished being used as a blit source.
        // Make it available to fragment shaders.
        VkImageMemoryBarrier toShaderRead{};
        toShaderRead.sType =
            VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;

        toShaderRead.srcAccessMask =
            VK_ACCESS_TRANSFER_READ_BIT;

        toShaderRead.dstAccessMask =
            VK_ACCESS_SHADER_READ_BIT;

        toShaderRead.oldLayout =
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

        toShaderRead.newLayout =
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        toShaderRead.srcQueueFamilyIndex =
            VK_QUEUE_FAMILY_IGNORED;

        toShaderRead.dstQueueFamilyIndex =
            VK_QUEUE_FAMILY_IGNORED;

        toShaderRead.image = destination;

        toShaderRead.subresourceRange.aspectMask = aspect;
        toShaderRead.subresourceRange.baseMipLevel = mip - 1;
        toShaderRead.subresourceRange.levelCount = 1;
        toShaderRead.subresourceRange.baseArrayLayer = 0;
        toShaderRead.subresourceRange.layerCount = 1;

        vkCmdPipelineBarrier(
            cmd,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            0,
            0, nullptr,
            0, nullptr,
            1, &toShaderRead
        );

        mipWidth = nextWidth;
        mipHeight = nextHeight;
    }

    // --------------------------------------------------
    // Transition the final mip level to shader-read.
    // --------------------------------------------------

    VkImageMemoryBarrier finalBarrier{};
    finalBarrier.sType =
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;

    finalBarrier.srcAccessMask =
        VK_ACCESS_TRANSFER_WRITE_BIT;

    finalBarrier.dstAccessMask =
        VK_ACCESS_SHADER_READ_BIT;

    finalBarrier.oldLayout =
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

    finalBarrier.newLayout =
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    finalBarrier.srcQueueFamilyIndex =
        VK_QUEUE_FAMILY_IGNORED;

    finalBarrier.dstQueueFamilyIndex =
        VK_QUEUE_FAMILY_IGNORED;

    finalBarrier.image = destination;

    finalBarrier.subresourceRange.aspectMask = aspect;
    finalBarrier.subresourceRange.baseMipLevel = mipLevels - 1;
    finalBarrier.subresourceRange.levelCount = 1;
    finalBarrier.subresourceRange.baseArrayLayer = 0;
    finalBarrier.subresourceRange.layerCount = 1;

    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0,
        0, nullptr,
        0, nullptr,
        1, &finalBarrier
    );

    // Keep staging memory alive until this upload submission completes.
    slot.stagingBuffers.push_back(std::move(stagingBuffer));
}


void VulkanUploadContext::uploadCompressedImage(
    const void* data,
    VkDeviceSize size,
    VkImage destination,
    VkExtent3D extent,
    VkFormat format,
    const std::vector<VkDeviceSize>& mipOffsets,
    const std::vector<VkDeviceSize>& mipSizes,
    VkImageAspectFlags aspect
)
{
    if (!recording)
        throw std::runtime_error("Call VulkanUploadContext::begin() before uploading an image.");
    if (!data || size == 0 || destination == VK_NULL_HANDLE ||
        extent.width == 0 || extent.height == 0 || extent.depth != 1 ||
        mipOffsets.empty() || mipOffsets.size() != mipSizes.size())
        throw std::invalid_argument("Invalid compressed image upload arguments.");
    if (format != VK_FORMAT_BC5_UNORM_BLOCK &&
        format != VK_FORMAT_BC7_UNORM_BLOCK &&
        format != VK_FORMAT_BC7_SRGB_BLOCK)
        throw std::invalid_argument("Compressed upload supports BC5 and BC7 formats only.");

    VkFormatProperties properties{};
    vkGetPhysicalDeviceFormatProperties(context.getPhysicalDevice(), format, &properties);
    if ((properties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) == 0)
        throw std::runtime_error("GPU does not support sampling this BC texture format.");

    const uint32_t mipLevels = static_cast<uint32_t>(mipOffsets.size());
    const VkDeviceSize blockBytes = 16; // BC5 and BC7 are both 16 bytes per 4x4 block.
    uint32_t mipWidth = extent.width;
    uint32_t mipHeight = extent.height;
    VkDeviceSize previousEnd = 0;
    std::vector<VkBufferImageCopy> regions;
    regions.reserve(mipLevels);

    for (uint32_t mip = 0; mip < mipLevels; ++mip)
    {
        const VkDeviceSize blocksX = std::max<VkDeviceSize>(1, (static_cast<VkDeviceSize>(mipWidth) + 3) / 4);
        const VkDeviceSize blocksY = std::max<VkDeviceSize>(1, (static_cast<VkDeviceSize>(mipHeight) + 3) / 4);
        const VkDeviceSize expectedSize = blocksX * blocksY * blockBytes;
        const VkDeviceSize offset = mipOffsets[mip];
        const VkDeviceSize mipSize = mipSizes[mip];

        if ((offset & 3) != 0 || mipSize != expectedSize ||
            offset != previousEnd || offset > size || mipSize > size - offset)
            throw std::invalid_argument("Compressed mip offsets/sizes are invalid or do not match the BC format.");

        VkBufferImageCopy region{};
        region.bufferOffset = offset;
        region.bufferRowLength = 0;
        region.bufferImageHeight = 0;
        region.imageSubresource.aspectMask = aspect;
        region.imageSubresource.mipLevel = mip;
        region.imageSubresource.baseArrayLayer = 0;
        region.imageSubresource.layerCount = 1;
        region.imageOffset = { 0, 0, 0 };
        region.imageExtent = { mipWidth, mipHeight, 1 };
        regions.push_back(region);

        previousEnd = offset + mipSize;
        mipWidth = std::max(1u, mipWidth / 2);
        mipHeight = std::max(1u, mipHeight / 2);
    }

    if (previousEnd != size)
        throw std::invalid_argument("Compressed image payload contains missing or trailing bytes.");

    UploadSlot& slot = slots[currentSlot];
    auto stagingBuffer = std::make_unique<VulkanBuffer>(
        context,
        size,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
    );
    stagingBuffer->write(data, size);

    VkCommandBuffer cmd = slot.commandBuffer->getHandle();
    VkImageMemoryBarrier toTransfer{};
    toTransfer.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toTransfer.srcAccessMask = 0;
    toTransfer.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    toTransfer.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    toTransfer.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    toTransfer.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toTransfer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toTransfer.image = destination;
    toTransfer.subresourceRange.aspectMask = aspect;
    toTransfer.subresourceRange.baseMipLevel = 0;
    toTransfer.subresourceRange.levelCount = mipLevels;
    toTransfer.subresourceRange.baseArrayLayer = 0;
    toTransfer.subresourceRange.layerCount = 1;

    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &toTransfer
    );

    vkCmdCopyBufferToImage(
        cmd,
        stagingBuffer->getHandle(),
        destination,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        static_cast<uint32_t>(regions.size()),
        regions.data()
    );

    VkImageMemoryBarrier toShaderRead{};
    toShaderRead.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toShaderRead.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    toShaderRead.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    toShaderRead.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    toShaderRead.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    toShaderRead.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toShaderRead.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toShaderRead.image = destination;
    toShaderRead.subresourceRange.aspectMask = aspect;
    toShaderRead.subresourceRange.baseMipLevel = 0;
    toShaderRead.subresourceRange.levelCount = mipLevels;
    toShaderRead.subresourceRange.baseArrayLayer = 0;
    toShaderRead.subresourceRange.layerCount = 1;

    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &toShaderRead
    );

    slot.stagingBuffers.push_back(std::move(stagingBuffer));
}

void VulkanUploadContext::uploadUncompressedImage(
    const void* data,
    VkDeviceSize size,
    VkImage destination,
    VkExtent3D extent,
    VkFormat format,
    const std::vector<VkDeviceSize>& mipOffsets,
    const std::vector<VkDeviceSize>& mipSizes,
    VkImageAspectFlags aspect
)
{
    if (!recording)
        throw std::runtime_error(
            "Call begin() before uploading an uncompressed image."
        );

    if (!data || size == 0 ||
        destination == VK_NULL_HANDLE ||
        extent.width == 0 || extent.height == 0 ||
        extent.depth != 1 ||
        mipOffsets.empty() ||
        mipOffsets.size() != mipSizes.size())
    {
        throw std::invalid_argument(
            "Invalid uncompressed image upload arguments."
        );
    }

    // The BRDF LUT uses two 16-bit floating-point channels.
    if (format != VK_FORMAT_R16G16_SFLOAT)
        throw std::invalid_argument(
            "Uncompressed upload currently supports RG16F only."
        );

    VkFormatProperties properties{};

    vkGetPhysicalDeviceFormatProperties(
        context.getPhysicalDevice(),
        format,
        &properties
    );

    const VkFormatFeatureFlags required =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
        VK_FORMAT_FEATURE_TRANSFER_DST_BIT;

    if ((properties.optimalTilingFeatures & required) != required)
        throw std::runtime_error(
            "GPU does not support sampling and uploading RG16F images."
        );

    const uint32_t mipLevels =
        static_cast<uint32_t>(mipOffsets.size());

    std::vector<VkBufferImageCopy> regions;
    regions.reserve(mipLevels);

    VkDeviceSize previousEnd = 0;

    uint32_t mipWidth = extent.width;
    uint32_t mipHeight = extent.height;

    for (uint32_t mip = 0; mip < mipLevels; ++mip)
    {
        const VkDeviceSize expectedSize =
            static_cast<VkDeviceSize>(mipWidth) *
            mipHeight * 4; // RG16F = 4 bytes per pixel.

        const VkDeviceSize offset = mipOffsets[mip];
        const VkDeviceSize mipSize = mipSizes[mip];

        if ((offset & 3) != 0 ||
            offset != previousEnd ||
            mipSize != expectedSize ||
            offset > size ||
            mipSize > size - offset)
        {
            throw std::invalid_argument(
                "Invalid RG16F mip offsets or sizes."
            );
        }

        VkBufferImageCopy region{};

        region.bufferOffset = offset;

        region.imageSubresource.aspectMask = aspect;
        region.imageSubresource.mipLevel = mip;
        region.imageSubresource.baseArrayLayer = 0;
        region.imageSubresource.layerCount = 1;

        region.imageOffset = { 0, 0, 0 };
        region.imageExtent = {
            mipWidth,
            mipHeight,
            1
        };

        regions.push_back(region);

        previousEnd = offset + mipSize;

        mipWidth = std::max(1u, mipWidth / 2);
        mipHeight = std::max(1u, mipHeight / 2);
    }

    if (previousEnd != size)
        throw std::invalid_argument(
            "RG16F image payload contains missing or trailing bytes."
        );

    UploadSlot& slot = slots[currentSlot];

    auto stagingBuffer = std::make_unique<VulkanBuffer>(
        context,
        size,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
    );

    stagingBuffer->write(data, size);

    VkCommandBuffer cmd = slot.commandBuffer->getHandle();

    VkImageMemoryBarrier toTransfer{};

    toTransfer.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toTransfer.srcAccessMask = 0;
    toTransfer.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;

    toTransfer.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    toTransfer.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

    toTransfer.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toTransfer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;

    toTransfer.image = destination;

    toTransfer.subresourceRange.aspectMask = aspect;
    toTransfer.subresourceRange.baseMipLevel = 0;
    toTransfer.subresourceRange.levelCount = mipLevels;
    toTransfer.subresourceRange.baseArrayLayer = 0;
    toTransfer.subresourceRange.layerCount = 1;

    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0,
        0, nullptr,
        0, nullptr,
        1, &toTransfer
    );

    vkCmdCopyBufferToImage(
        cmd,
        stagingBuffer->getHandle(),
        destination,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        static_cast<uint32_t>(regions.size()),
        regions.data()
    );

    VkImageMemoryBarrier toShaderRead{};

    toShaderRead.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toShaderRead.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    toShaderRead.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

    toShaderRead.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    toShaderRead.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    toShaderRead.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toShaderRead.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;

    toShaderRead.image = destination;

    toShaderRead.subresourceRange.aspectMask = aspect;
    toShaderRead.subresourceRange.baseMipLevel = 0;
    toShaderRead.subresourceRange.levelCount = mipLevels;
    toShaderRead.subresourceRange.baseArrayLayer = 0;
    toShaderRead.subresourceRange.layerCount = 1;

    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0,
        0, nullptr,
        0, nullptr,
        1, &toShaderRead
    );

    slot.stagingBuffers.push_back(std::move(stagingBuffer));
}

void VulkanUploadContext::uploadCubeImage(
    const void* data,
    VkDeviceSize size,
    VkImage destination,
    VkExtent3D extent,
    VkFormat format,
    const std::vector<VkDeviceSize>& mipOffsets,
    const std::vector<VkDeviceSize>& mipSizes,
    VkImageAspectFlags aspect
)
{
    if (!recording)
        throw std::runtime_error(
            "Call VulkanUploadContext::begin() before uploading a cubemap."
        );

    if (!data ||
        size == 0 ||
        destination == VK_NULL_HANDLE ||
        extent.width == 0 ||
        extent.height == 0 ||
        extent.depth != 1 ||
        extent.width != extent.height ||
        mipOffsets.empty() ||
        mipOffsets.size() != mipSizes.size() ||
        mipOffsets.size() % 6 != 0)
    {
        throw std::invalid_argument(
            "Invalid cubemap upload arguments."
        );
    }

    if (format != VK_FORMAT_R16G16B16A16_SFLOAT)
        throw std::invalid_argument(
            "Cubemap upload currently supports RGBA16F only."
        );

    const uint32_t mipLevels =
        static_cast<uint32_t>(mipOffsets.size() / 6);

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
            "GPU does not support sampling and transfer uploads "
            "for the RGBA16F cubemap format."
        );
    }

    // --------------------------------------------------
    // Validate payload and build copy regions.
    // --------------------------------------------------

    std::vector<VkBufferImageCopy> regions;
    regions.reserve(mipOffsets.size());

    VkDeviceSize previousEnd = 0;

    for (uint32_t face = 0; face < 6; ++face)
    {
        uint32_t mipWidth = extent.width;
        uint32_t mipHeight = extent.height;

        for (uint32_t mip = 0; mip < mipLevels; ++mip)
        {
            const size_t index =
                static_cast<size_t>(face) * mipLevels + mip;

            const VkDeviceSize expectedSize =
                static_cast<VkDeviceSize>(mipWidth) *
                mipHeight * 8; // RGBA16F = 8 bytes per pixel.

            const VkDeviceSize offset = mipOffsets[index];
            const VkDeviceSize mipSize = mipSizes[index];

            if ((offset & 3) != 0 ||
                offset != previousEnd ||
                mipSize != expectedSize ||
                offset > size ||
                mipSize > size - offset)
            {
                throw std::invalid_argument(
                    "Invalid cubemap face/mip offsets or sizes."
                );
            }

            VkBufferImageCopy region{};

            region.bufferOffset = offset;

            region.imageSubresource.aspectMask = aspect;
            region.imageSubresource.mipLevel = mip;
            region.imageSubresource.baseArrayLayer = face;
            region.imageSubresource.layerCount = 1;

            region.imageOffset = { 0, 0, 0 };
            region.imageExtent = {
                mipWidth,
                mipHeight,
                1
            };

            regions.push_back(region);

            previousEnd = offset + mipSize;

            mipWidth = std::max(1u, mipWidth / 2);
            mipHeight = std::max(1u, mipHeight / 2);
        }
    }

    if (previousEnd != size)
        throw std::invalid_argument(
            "Cubemap payload contains missing or trailing bytes."
        );

    // --------------------------------------------------
    // Create staging buffer.
    // --------------------------------------------------

    UploadSlot& slot = slots[currentSlot];

    auto stagingBuffer = std::make_unique<VulkanBuffer>(
        context,
        size,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
    );

    stagingBuffer->write(data, size);

    VkCommandBuffer cmd =
        slot.commandBuffer->getHandle();

    // --------------------------------------------------
    // Transition all faces and mip levels.
    // --------------------------------------------------

    VkImageMemoryBarrier toTransfer{};

    toTransfer.sType =
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;

    toTransfer.srcAccessMask = 0;
    toTransfer.dstAccessMask =
        VK_ACCESS_TRANSFER_WRITE_BIT;

    toTransfer.oldLayout =
        VK_IMAGE_LAYOUT_UNDEFINED;

    toTransfer.newLayout =
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

    toTransfer.srcQueueFamilyIndex =
        VK_QUEUE_FAMILY_IGNORED;

    toTransfer.dstQueueFamilyIndex =
        VK_QUEUE_FAMILY_IGNORED;

    toTransfer.image = destination;

    toTransfer.subresourceRange.aspectMask = aspect;
    toTransfer.subresourceRange.baseMipLevel = 0;
    toTransfer.subresourceRange.levelCount = mipLevels;
    toTransfer.subresourceRange.baseArrayLayer = 0;
    toTransfer.subresourceRange.layerCount = 6;

    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0,
        0, nullptr,
        0, nullptr,
        1, &toTransfer
    );

    // --------------------------------------------------
    // Copy all faces and mip levels.
    // --------------------------------------------------

    vkCmdCopyBufferToImage(
        cmd,
        stagingBuffer->getHandle(),
        destination,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        static_cast<uint32_t>(regions.size()),
        regions.data()
    );

    // --------------------------------------------------
    // Transition the complete cubemap to shader-read.
    // --------------------------------------------------

    VkImageMemoryBarrier toShaderRead{};

    toShaderRead.sType =
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;

    toShaderRead.srcAccessMask =
        VK_ACCESS_TRANSFER_WRITE_BIT;

    toShaderRead.dstAccessMask =
        VK_ACCESS_SHADER_READ_BIT;

    toShaderRead.oldLayout =
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

    toShaderRead.newLayout =
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    toShaderRead.srcQueueFamilyIndex =
        VK_QUEUE_FAMILY_IGNORED;

    toShaderRead.dstQueueFamilyIndex =
        VK_QUEUE_FAMILY_IGNORED;

    toShaderRead.image = destination;

    toShaderRead.subresourceRange.aspectMask = aspect;
    toShaderRead.subresourceRange.baseMipLevel = 0;
    toShaderRead.subresourceRange.levelCount = mipLevels;
    toShaderRead.subresourceRange.baseArrayLayer = 0;
    toShaderRead.subresourceRange.layerCount = 6;

    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0,
        0, nullptr,
        0, nullptr,
        1, &toShaderRead
    );

    slot.stagingBuffers.push_back(
        std::move(stagingBuffer)
    );
}

void VulkanUploadContext::abort()
{
    if (!recording)
    {
        throw std::runtime_error(
            "Cannot abort an upload context that is not recording."
        );
    }

    UploadSlot& slot = slots[currentSlot];

    // Discard all recorded commands.
    slot.commandBuffer->abort();

    // None of these staging buffers were submitted.
    slot.stagingBuffers.clear();
    slot.destinationBuffers.clear();

    slot.retireValue = 0;

    recording = false;

    // Keep currentSlot unchanged. It can be reused immediately.
}

uint64_t VulkanUploadContext::submit()
{
    if (!recording)
    {
        throw std::runtime_error(
            "Upload context is not recording."
        );
    }

    UploadSlot& slot = slots[currentSlot];

    // Finish recording. If this fails, recording remains true
    // and the caller can abort the command buffer.
    slot.commandBuffer->end();

    // If this throws, the submission was not accepted.
    // The caller can safely abort and retry.
    queue.submit(
        *slot.commandBuffer,
        {},
        {},
        {},
        VK_NULL_HANDLE
    );

    // --------------------------------------------------
    // Submission accepted: commit the upload slot.
    // Nothing below should throw.
    // --------------------------------------------------

    const uint64_t retireValue =
        queue.getLastSubmittedValue();

    slot.retireValue = retireValue;

    recording = false;

    currentSlot = (currentSlot + 1) %
        static_cast<uint32_t>(slots.size());

    // Keep staging buffers owned by this slot until its
    // retire value completes. Their lifetime is protected
    // by the slot itself.
    //
    // Mark destination buffers so their allocations cannot
    // be released before this upload completes.
    for (VulkanBuffer* destination : slot.destinationBuffers)
    {
        if (destination)
            destination->markUsed(retireValue);
    }

    slot.destinationBuffers.clear();

    return retireValue;
}
bool VulkanUploadContext::isRecording() const
{
    return recording;
}
