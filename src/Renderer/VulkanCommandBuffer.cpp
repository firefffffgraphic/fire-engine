
#include "VulkanCommandBuffer.h"
#include "VulkanCommandPool.h"
#include "VulkanContext.h"
#include "VulkanRenderTarget.h"
#include "VulkanReadbackBuffer.h"

#include <stdexcept>
#include <iostream>

VulkanCommandBuffer::VulkanCommandBuffer(
    VulkanContext& context,
    VulkanCommandPool& pool
)
    : context(context),
    pool(pool)
{
    VkCommandBufferAllocateInfo allocationInfo{};

    allocationInfo.sType =
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;

    allocationInfo.commandPool = pool.getHandle();

    allocationInfo.level =
        VK_COMMAND_BUFFER_LEVEL_PRIMARY;

    allocationInfo.commandBufferCount = 1;

    if (vkAllocateCommandBuffers(
        context.getDevice(),
        &allocationInfo,
        &commandBuffer
    ) != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to allocate Vulkan command buffer!"
        );
    }

    std::cout << "Vulkan command buffer allocated!\n";
}

VulkanCommandBuffer::~VulkanCommandBuffer()
{
    if (commandBuffer != VK_NULL_HANDLE)
    {
        vkFreeCommandBuffers(
            context.getDevice(),
            pool.getHandle(),
            1,
            &commandBuffer
        );

        commandBuffer = VK_NULL_HANDLE;
    }
}

void VulkanCommandBuffer::begin(
    VkCommandBufferUsageFlags flags
)
{
    if (recording)
    {
        throw std::runtime_error(
            "Cannot begin a command buffer that is already recording."
        );
    }

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType =
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;

    beginInfo.flags = flags;

    VkResult result = vkBeginCommandBuffer(
        commandBuffer,
        &beginInfo
    );

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to begin Vulkan command buffer: " +
            std::to_string(result)
        );
    }

    recording = true;
}

void VulkanCommandBuffer::end()
{
    if (!recording)
    {
        throw std::runtime_error(
            "Cannot end a command buffer that is not recording."
        );
    }

    VkResult result = vkEndCommandBuffer(commandBuffer);

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to end Vulkan command buffer: " +
            std::to_string(result)
        );
    }

    recording = false;
}

void VulkanCommandBuffer::reset()
{
    if (recording)
    {
        throw std::runtime_error(
            "Cannot reset a command buffer while it is recording."
        );
    }

    VkResult result = vkResetCommandBuffer(
        commandBuffer,
        0
    );

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to reset Vulkan command buffer: " +
            std::to_string(result)
        );
    }
}

VkCommandBuffer VulkanCommandBuffer::getHandle() const
{
    return commandBuffer;
}

void VulkanCommandBuffer::beginRendering(
    VulkanRenderTarget& renderTarget,
    const VkClearColorValue& clearColor)
{
    VkExtent2D extent = renderTarget.getExtent();

    // Transition the images on their first use.
    if (!renderTarget.hasBeenInitialized())
    {
        VkImageMemoryBarrier barriers[2]{};

        // Color image.
        barriers[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barriers[0].srcAccessMask = 0;
        barriers[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        barriers[0].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barriers[0].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].image = renderTarget.getColorImage();
        barriers[0].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barriers[0].subresourceRange.baseMipLevel = 0;
        barriers[0].subresourceRange.levelCount = 1;
        barriers[0].subresourceRange.baseArrayLayer = 0;
        barriers[0].subresourceRange.layerCount = 1;

        // Depth image.
        barriers[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barriers[1].srcAccessMask = 0;
        barriers[1].dstAccessMask =
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        barriers[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barriers[1].newLayout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        barriers[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[1].image = renderTarget.getDepthImage();
        {
            // Combined depth/stencil formats require both aspects in a barrier.
            const VkFormat depthFormat = renderTarget.getDepthFormat();

            const bool hasStencil =
                depthFormat == VK_FORMAT_D32_SFLOAT_S8_UINT ||
                depthFormat == VK_FORMAT_D24_UNORM_S8_UINT ||
                depthFormat == VK_FORMAT_D16_UNORM_S8_UINT;

            barriers[1].subresourceRange.aspectMask =
                VK_IMAGE_ASPECT_DEPTH_BIT |
                (hasStencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
        }
        barriers[1].subresourceRange.baseMipLevel = 0;
        barriers[1].subresourceRange.levelCount = 1;
        barriers[1].subresourceRange.baseArrayLayer = 0;
        barriers[1].subresourceRange.layerCount = 1;

        vkCmdPipelineBarrier(
            commandBuffer,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
            0,
            0, nullptr,
            0, nullptr,
            2, barriers
        );

        renderTarget.markInitialized();
    }

    VkRenderingAttachmentInfo colorAttachment{};
    colorAttachment.sType =
        VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    colorAttachment.imageView = renderTarget.getColorImageView();
    colorAttachment.imageLayout =
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    colorAttachment.clearValue.color = clearColor;

    VkRenderingAttachmentInfo depthAttachment{};
    depthAttachment.sType =
        VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    depthAttachment.imageView = renderTarget.getDepthImageView();
    depthAttachment.imageLayout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    depthAttachment.clearValue.depthStencil = { 1.0f, 0 };

    VkRenderingInfo renderingInfo{};
    renderingInfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    renderingInfo.renderArea.offset = { 0, 0 };
    renderingInfo.renderArea.extent = extent;
    renderingInfo.layerCount = 1;
    renderingInfo.colorAttachmentCount = 1;
    renderingInfo.pColorAttachments = &colorAttachment;
    renderingInfo.pDepthAttachment = &depthAttachment;

    vkCmdBeginRendering(commandBuffer, &renderingInfo);
}

void VulkanCommandBuffer::endRendering()
{
    vkCmdEndRendering(commandBuffer);
}

void VulkanCommandBuffer::copyColorToBuffer(
    VulkanRenderTarget& renderTarget,
    VulkanReadbackBuffer& readbackBuffer)
{
    VkImage image = renderTarget.getColorImage();
    VkExtent2D extent = renderTarget.getExtent();

    // Color attachment -> transfer source.
    VkImageMemoryBarrier toTransfer{};
    toTransfer.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toTransfer.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    toTransfer.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    toTransfer.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    toTransfer.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    toTransfer.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toTransfer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toTransfer.image = image;
    toTransfer.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    toTransfer.subresourceRange.baseMipLevel = 0;
    toTransfer.subresourceRange.levelCount = 1;
    toTransfer.subresourceRange.baseArrayLayer = 0;
    toTransfer.subresourceRange.layerCount = 1;

    vkCmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0,
        0, nullptr,
        0, nullptr,
        1, &toTransfer
    );

    VkBufferImageCopy copyRegion{};
    copyRegion.bufferOffset = 0;
    copyRegion.bufferRowLength = 0;
    copyRegion.bufferImageHeight = 0;
    copyRegion.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    copyRegion.imageSubresource.mipLevel = 0;
    copyRegion.imageSubresource.baseArrayLayer = 0;
    copyRegion.imageSubresource.layerCount = 1;
    copyRegion.imageOffset = { 0, 0, 0 };
    copyRegion.imageExtent = { extent.width, extent.height, 1 };

    vkCmdCopyImageToBuffer(
        commandBuffer,
        image,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        readbackBuffer.getBuffer(),
        1,
        &copyRegion
    );

    // Transfer source -> color attachment, ready for the next frame.
    VkImageMemoryBarrier toColorAttachment{};
    toColorAttachment.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toColorAttachment.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    toColorAttachment.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    toColorAttachment.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    toColorAttachment.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    toColorAttachment.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toColorAttachment.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toColorAttachment.image = image;
    toColorAttachment.subresourceRange = toTransfer.subresourceRange;

    vkCmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        0,
        0, nullptr,
        0, nullptr,
        1, &toColorAttachment
    );
    VkBufferMemoryBarrier hostBarrier{};
    hostBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    hostBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    hostBarrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    hostBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    hostBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    hostBarrier.buffer = readbackBuffer.getBuffer();
    hostBarrier.offset = 0;
    hostBarrier.size = VK_WHOLE_SIZE;

    vkCmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT,
        0,
        0, nullptr,
        1, &hostBarrier,
        0, nullptr
    );
}


void VulkanCommandBuffer::blitToSwapchainImage(
    VulkanRenderTarget& renderTarget,
    VkImage swapchainImage,
    VkExtent2D swapchainExtent
)
{
    VkImage sourceImage = renderTarget.getColorImage();

    // Offscreen image: COLOR_ATTACHMENT -> TRANSFER_SRC
    VkImageMemoryBarrier sourceToTransfer{};
    sourceToTransfer.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    sourceToTransfer.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    sourceToTransfer.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    sourceToTransfer.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    sourceToTransfer.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    sourceToTransfer.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    sourceToTransfer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    sourceToTransfer.image = sourceImage;
    sourceToTransfer.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    sourceToTransfer.subresourceRange.baseMipLevel = 0;
    sourceToTransfer.subresourceRange.levelCount = 1;
    sourceToTransfer.subresourceRange.baseArrayLayer = 0;
    sourceToTransfer.subresourceRange.layerCount = 1;

    vkCmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0,
        0, nullptr,
        0, nullptr,
        1, &sourceToTransfer
    );

    // Swapchain image: UNDEFINED -> TRANSFER_DST.
    // The blit overwrites the whole image, so old contents are not
    // preserved. srcStage is TRANSFER to match the stage the
    // image-available semaphore waits on (see VulkanPresenter), which
    // orders this layout transition after the acquire.
    VkImageMemoryBarrier destinationToTransfer{};
    destinationToTransfer.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    destinationToTransfer.srcAccessMask = 0;
    destinationToTransfer.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    destinationToTransfer.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    destinationToTransfer.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    destinationToTransfer.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    destinationToTransfer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    destinationToTransfer.image = swapchainImage;
    destinationToTransfer.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    destinationToTransfer.subresourceRange.baseMipLevel = 0;
    destinationToTransfer.subresourceRange.levelCount = 1;
    destinationToTransfer.subresourceRange.baseArrayLayer = 0;
    destinationToTransfer.subresourceRange.layerCount = 1;

    vkCmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0,
        0, nullptr,
        0, nullptr,
        1, &destinationToTransfer
    );

    // Blit the offscreen image into the swapchain image.
    VkExtent2D sourceExtent = renderTarget.getExtent();

    VkImageBlit blit{};
    blit.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    blit.srcSubresource.mipLevel = 0;
    blit.srcSubresource.baseArrayLayer = 0;
    blit.srcSubresource.layerCount = 1;
    blit.srcOffsets[0] = { 0, 0, 0 };
    blit.srcOffsets[1] = {
        static_cast<int32_t>(sourceExtent.width),
        static_cast<int32_t>(sourceExtent.height),
        1
    };

    blit.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    blit.dstSubresource.mipLevel = 0;
    blit.dstSubresource.baseArrayLayer = 0;
    blit.dstSubresource.layerCount = 1;
    blit.dstOffsets[0] = { 0, 0, 0 };
    blit.dstOffsets[1] = {
        static_cast<int32_t>(swapchainExtent.width),
        static_cast<int32_t>(swapchainExtent.height),
        1
    };

    vkCmdBlitImage(
        commandBuffer,
        sourceImage,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        swapchainImage,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        1,
        &blit,
        VK_FILTER_NEAREST
    );

    // Swapchain image: TRANSFER_DST -> PRESENT
    VkImageMemoryBarrier destinationToPresent{};
    destinationToPresent.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    destinationToPresent.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    destinationToPresent.dstAccessMask = 0;
    destinationToPresent.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    destinationToPresent.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    destinationToPresent.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    destinationToPresent.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    destinationToPresent.image = swapchainImage;
    destinationToPresent.subresourceRange = destinationToTransfer.subresourceRange;

    vkCmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
        0,
        0, nullptr,
        0, nullptr,
        1, &destinationToPresent
    );

    // Restore the offscreen image for the next render.
    VkImageMemoryBarrier sourceToColor{};
    sourceToColor.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    sourceToColor.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    sourceToColor.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    sourceToColor.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    sourceToColor.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    sourceToColor.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    sourceToColor.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    sourceToColor.image = sourceImage;
    sourceToColor.subresourceRange = sourceToTransfer.subresourceRange;

    vkCmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        0,
        0, nullptr,
        0, nullptr,
        1, &sourceToColor
    );
}

void VulkanCommandBuffer::abort()
{
    if (commandBuffer == VK_NULL_HANDLE)
        throw std::runtime_error("Cannot abort a null command buffer.");

    // This command buffer must not be pending on the GPU.
    // UploadContext only calls this for work that was not submitted.
    const VkResult result = vkResetCommandBuffer(
        commandBuffer,
        0
    );

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to abort Vulkan command buffer: " +
            std::to_string(result)
        );
    }

    recording = false;
}

