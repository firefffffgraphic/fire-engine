
#include "VulkanSync.h"
#include "VulkanContext.h"

#include <stdexcept>
#include <string>

VulkanSync::VulkanSync(
    VulkanContext& context,
    uint32_t framesInFlight,
    uint32_t swapchainImageCount
)
    : context(context),
    framesInFlight(framesInFlight)
{
    if (framesInFlight == 0 || swapchainImageCount == 0)
    {
        throw std::runtime_error(
            "Invalid synchronization object counts."
        );
    }

    try
    {
        createSyncObjects(swapchainImageCount);
    }
    catch (...)
    {
        cleanup();
        throw;
    }
}

VulkanSync::~VulkanSync()
{
    cleanup();
}

void VulkanSync::createSyncObjects(uint32_t swapchainImageCount)
{
    VkDevice device = context.getDevice();

    imageAvailableSemaphores.resize(
        framesInFlight,
        VK_NULL_HANDLE
    );

    inFlightFences.resize(
        framesInFlight,
        VK_NULL_HANDLE
    );

    acquireFences.resize(
        framesInFlight,
        VK_NULL_HANDLE
    );

    renderFinishedSemaphores.resize(
        swapchainImageCount,
        VK_NULL_HANDLE
    );

    imagesInFlight.resize(
        swapchainImageCount,
        VK_NULL_HANDLE
    );

    VkSemaphoreCreateInfo semaphoreInfo{};
    semaphoreInfo.sType =
        VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

    VkFenceCreateInfo frameFenceInfo{};
    frameFenceInfo.sType =
        VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    frameFenceInfo.flags =
        VK_FENCE_CREATE_SIGNALED_BIT;

    VkFenceCreateInfo acquireFenceInfo{};
    acquireFenceInfo.sType =
        VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;

    // Frame-slot synchronization objects.
    for (uint32_t i = 0; i < framesInFlight; ++i)
    {
        VkResult result = vkCreateSemaphore(
            device,
            &semaphoreInfo,
            nullptr,
            &imageAvailableSemaphores[i]
        );

        if (result != VK_SUCCESS)
        {
            throw std::runtime_error(
                "Failed to create image-available semaphore: " +
                std::to_string(result)
            );
        }

        result = vkCreateFence(
            device,
            &frameFenceInfo,
            nullptr,
            &inFlightFences[i]
        );

        if (result != VK_SUCCESS)
        {
            throw std::runtime_error(
                "Failed to create in-flight fence: " +
                std::to_string(result)
            );
        }

        result = vkCreateFence(
            device,
            &acquireFenceInfo,
            nullptr,
            &acquireFences[i]
        );

        if (result != VK_SUCCESS)
        {
            throw std::runtime_error(
                "Failed to create image-acquisition fence: " +
                std::to_string(result)
            );
        }
    }

    // One presentation semaphore per swapchain image.
    for (uint32_t i = 0; i < swapchainImageCount; ++i)
    {
        VkResult result = vkCreateSemaphore(
            device,
            &semaphoreInfo,
            nullptr,
            &renderFinishedSemaphores[i]
        );

        if (result != VK_SUCCESS)
        {
            throw std::runtime_error(
                "Failed to create render-finished semaphore: " +
                std::to_string(result)
            );
        }
    }
}

void VulkanSync::cleanup()
{
    VkDevice device = context.getDevice();

    if (device == VK_NULL_HANDLE)
        return;

    for (VkSemaphore semaphore : imageAvailableSemaphores)
    {
        if (semaphore != VK_NULL_HANDLE)
        {
            vkDestroySemaphore(
                device,
                semaphore,
                nullptr
            );
        }
    }

    for (VkSemaphore semaphore : renderFinishedSemaphores)
    {
        if (semaphore != VK_NULL_HANDLE)
        {
            vkDestroySemaphore(
                device,
                semaphore,
                nullptr
            );
        }
    }

    for (VkFence fence : inFlightFences)
    {
        if (fence != VK_NULL_HANDLE)
        {
            vkDestroyFence(
                device,
                fence,
                nullptr
            );
        }
    }

    for (VkFence fence : acquireFences)
    {
        if (fence != VK_NULL_HANDLE)
        {
            vkDestroyFence(
                device,
                fence,
                nullptr
            );
        }
    }

    imageAvailableSemaphores.clear();
    renderFinishedSemaphores.clear();

    inFlightFences.clear();
    acquireFences.clear();

    imagesInFlight.clear();

    currentFrame = 0;
}

void VulkanSync::waitForFrame()
{
    VkFence fence = inFlightFences[currentFrame];

    VkResult result = vkWaitForFences(
        context.getDevice(),
        1,
        &fence,
        VK_TRUE,
        UINT64_MAX
    );

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed waiting for frame fence: " +
            std::to_string(result)
        );
    }
}

void VulkanSync::waitForImage(uint32_t imageIndex)
{
    if (imageIndex >= imagesInFlight.size())
    {
        throw std::out_of_range(
            "Swapchain image index out of range."
        );
    }

    VkFence fence = imagesInFlight[imageIndex];

    if (fence == VK_NULL_HANDLE)
        return;

    VkResult result = vkWaitForFences(
        context.getDevice(),
        1,
        &fence,
        VK_TRUE,
        UINT64_MAX
    );

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed waiting for swapchain image fence: " +
            std::to_string(result)
        );
    }
}

void VulkanSync::resetFrameFence()
{
    VkFence fence = inFlightFences[currentFrame];

    VkResult result = vkResetFences(
        context.getDevice(),
        1,
        &fence
    );

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to reset frame fence: " +
            std::to_string(result)
        );
    }
}

void VulkanSync::resetAcquireFence()
{
    resetAcquireFence(currentFrame);
}

void VulkanSync::resetAcquireFence(uint32_t frameIndex)
{
    if (frameIndex >= acquireFences.size())
    {
        throw std::out_of_range(
            "Acquisition fence frame index out of range."
        );
    }

    VkFence fence = acquireFences[frameIndex];

    VkResult result = vkResetFences(
        context.getDevice(),
        1,
        &fence
    );

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to reset image-acquisition fence: " +
            std::to_string(result)
        );
    }
}

void VulkanSync::markImageInFlight(uint32_t imageIndex)
{
    if (imageIndex >= imagesInFlight.size())
    {
        throw std::out_of_range(
            "Swapchain image index out of range."
        );
    }

    imagesInFlight[imageIndex] =
        inFlightFences[currentFrame];
}

void VulkanSync::advanceFrame()
{
    currentFrame =
        (currentFrame + 1) % framesInFlight;
}

VkSemaphore VulkanSync::getImageAvailableSemaphore() const
{
    return imageAvailableSemaphores[currentFrame];
}

VkSemaphore VulkanSync::getRenderFinishedSemaphore(
    uint32_t imageIndex
) const
{
    if (imageIndex >= renderFinishedSemaphores.size())
    {
        throw std::out_of_range(
            "Swapchain image index out of range."
        );
    }

    return renderFinishedSemaphores[imageIndex];
}

VkFence VulkanSync::getInFlightFence() const
{
    return inFlightFences[currentFrame];
}

VkFence VulkanSync::getAcquireFence() const
{
    return getAcquireFence(currentFrame);
}

VkFence VulkanSync::getAcquireFence(uint32_t frameIndex) const
{
    if (frameIndex >= acquireFences.size())
    {
        throw std::out_of_range(
            "Acquisition fence frame index out of range."
        );
    }

    return acquireFences[frameIndex];
}

uint32_t VulkanSync::getCurrentFrame() const
{
    return currentFrame;
}

uint32_t VulkanSync::getFramesInFlight() const
{
    return framesInFlight;
}

bool VulkanSync::isFrameReady() const
{
    VkResult result = vkGetFenceStatus(
        context.getDevice(),
        inFlightFences[currentFrame]
    );

    if (result == VK_SUCCESS)
        return true;

    if (result == VK_NOT_READY)
        return false;

    throw std::runtime_error(
        "Failed to query frame fence status: " +
        std::to_string(result)
    );
}

bool VulkanSync::isAcquireFenceReady(uint32_t frameIndex) const
{
    VkFence fence = getAcquireFence(frameIndex);

    VkResult result = vkGetFenceStatus(
        context.getDevice(),
        fence
    );

    if (result == VK_SUCCESS)
        return true;

    if (result == VK_NOT_READY)
        return false;

    throw std::runtime_error(
        "Failed to query acquisition fence status: " +
        std::to_string(result)
    );
}

std::vector<VkSemaphore>
VulkanSync::recreateSwapchainResources(
    uint32_t swapchainImageCount
)
{
    if (swapchainImageCount == 0)
    {
        throw std::runtime_error(
            "Cannot create synchronization resources for zero swapchain images."
        );
    }

    VkDevice device = context.getDevice();

    // Create replacement resources first. If creation fails,
    // the currently active resources remain untouched.
    std::vector<VkSemaphore> newRenderFinishedSemaphores(
        swapchainImageCount,
        VK_NULL_HANDLE
    );

    std::vector<VkFence> newImagesInFlight(
        swapchainImageCount,
        VK_NULL_HANDLE
    );

    VkSemaphoreCreateInfo semaphoreInfo{};
    semaphoreInfo.sType =
        VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

    try
    {
        for (uint32_t i = 0; i < swapchainImageCount; ++i)
        {
            VkResult result = vkCreateSemaphore(
                device,
                &semaphoreInfo,
                nullptr,
                &newRenderFinishedSemaphores[i]
            );

            if (result != VK_SUCCESS)
            {
                throw std::runtime_error(
                    "Failed to recreate render-finished semaphore: " +
                    std::to_string(result)
                );
            }
        }
    }
    catch (...)
    {
        for (VkSemaphore semaphore : newRenderFinishedSemaphores)
        {
            if (semaphore != VK_NULL_HANDLE)
            {
                vkDestroySemaphore(
                    device,
                    semaphore,
                    nullptr
                );
            }
        }

        throw;
    }

    // Transfer old semaphore ownership to the caller.
    std::vector<VkSemaphore> oldRenderFinishedSemaphores =
        std::move(renderFinishedSemaphores);

    renderFinishedSemaphores =
        std::move(newRenderFinishedSemaphores);

    imagesInFlight =
        std::move(newImagesInFlight);

    return oldRenderFinishedSemaphores;
}
