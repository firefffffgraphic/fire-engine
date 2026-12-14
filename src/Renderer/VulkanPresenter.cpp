
#include "VulkanPresenter.h"

#include "VulkanContext.h"
#include "VulkanWindow.h"
#include "VulkanSwapchain.h"
#include "VulkanSync.h"
#include "VulkanFrameData.h"
#include "VulkanRenderTarget.h"
#include "VulkanCommandBuffer.h"
#include "VulkanCommandPool.h"
#include "VulkanQueue.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

VulkanPresenter::VulkanPresenter(
    VulkanContext& context,
    VulkanWindow& window,
    VulkanSwapchain& swapchain,
    VulkanSync& sync,
    std::vector<std::unique_ptr<VulkanFrameData>>& frames,
    VulkanQueue& queue
)
    : context(context),
    window(window),
    swapchain(swapchain),
    sync(sync),
    frames(frames),
    queue(queue)
{
    if (frames.empty())
    {
        throw std::runtime_error(
            "No frame resources were provided."
        );
    }

    if (frames.size() != sync.getFramesInFlight())
    {
        throw std::runtime_error(
            "Frame resource count does not match frames in flight."
        );
    }

    acquireRecords.resize(
        sync.getFramesInFlight()
    );
}

VulkanPresenter::~VulkanPresenter()
{
    // Final teardown fallback. Normal recreation never waits for
    // the whole device.
    //
    // Without VK_EXT_swapchain_maintenance1, Vulkan does not
    // provide a portable present-completion fence for shutdown.
    if (!retiredSwapchains.empty())
    {
        vkDeviceWaitIdle(context.getDevice());

        destroyRetiredSwapchains();
    }
}

bool VulkanPresenter::isFramePending(uint32_t frameIndex) const
{
    for (const PendingFrame& pending : pendingFrames)
    {
        if (pending.frameIndex == frameIndex)
            return true;
    }

    return false;
}

void VulkanPresenter::processAcquireCompletions()
{
    for (uint32_t i = 0; i < acquireRecords.size(); ++i)
    {
        AcquireRecord& record = acquireRecords[i];

        if (!record.pending)
            continue;

        if (!sync.isAcquireFenceReady(i))
            continue;

        // The acquisition fence has signaled. This proves that
        // the previously presented use of this image has completed.
        const bool completesRetirement =
            record.completesFirstPresentation &&
            record.swapchainGeneration == swapchainGeneration;

        record.pending = false;
        record.completesFirstPresentation = false;

        if (completesRetirement)
        {
            destroyRetiredSwapchains();

            firstPresentationPending = false;
        }
    }
}

void VulkanPresenter::destroyRetiredSwapchains()
{
    VkDevice device = context.getDevice();

    for (RetiredSwapchain& retired : retiredSwapchains)
    {
        // The old presentation waits are now known to be complete.
        for (VkSemaphore semaphore : retired.renderFinishedSemaphores)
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

        retired.renderFinishedSemaphores.clear();

        if (retired.handle != VK_NULL_HANDLE)
        {
            swapchain.destroyRetired(retired.handle);
            retired.handle = VK_NULL_HANDLE;
        }
    }

    retiredSwapchains.clear();
}

VulkanFrameData* VulkanPresenter::beginFrame()
{
    if (frameActive)
    {
        throw std::runtime_error(
            "beginFrame() called before submitFrame()."
        );
    }

    processAcquireCompletions();

    if (window.wasResized())
    {
        recreateSwapchain();
        return nullptr;
    }

    const uint64_t completedValue =
        queue.getCompletedValue();

    for (uint32_t offset = 0; offset < frames.size(); ++offset)
    {
        const uint32_t index =
            (nextFrameIndex + offset) %
            static_cast<uint32_t>(frames.size());

        if (isFramePending(index))
            continue;

        VulkanFrameData& frame = *frames[index];

        if (frame.getLastUseTimelineValue() <= completedValue)
        {
            frame.begin(completedValue);

            activeFrameIndex = index;
            frameActive = true;

            return &frame;
        }
    }

    uint64_t earliestRetireValue =
        std::numeric_limits<uint64_t>::max();

    for (const auto& frame : frames)
    {
        const uint64_t value =
            frame->getLastUseTimelineValue();

        if (value > completedValue)
        {
            earliestRetireValue =
                std::min(earliestRetireValue, value);
        }
    }

    if (earliestRetireValue !=
        std::numeric_limits<uint64_t>::max())
    {
        queue.waitForValue(earliestRetireValue);
    }

    return nullptr;
}

void VulkanPresenter::submitFrame()
{
    if (!frameActive)
    {
        throw std::runtime_error(
            "submitFrame() called without beginFrame()."
        );
    }

    VulkanFrameData& frame = *frames[activeFrameIndex];

    if (frame.isRecording())
    {
        throw std::runtime_error(
            "Cannot submit a frame that is still recording."
        );
    }

    queue.submit(
        frame.getRenderCommandBuffer(),
        {},
        {},
        {},
        VK_NULL_HANDLE
    );

    const uint64_t renderValue =
        queue.getLastSubmittedValue();

    frame.markUsed(renderValue);
    frame.markGpuTimestampSubmitted(renderValue);

    pendingFrames.push_back({
        activeFrameIndex,
        renderValue,
        nextSequence++
        });

    nextFrameIndex =
        (activeFrameIndex + 1) %
        static_cast<uint32_t>(frames.size());

    frameActive = false;
}

bool VulkanPresenter::presentLatestCompletedFrame()
{
    if (frameActive)
    {
        throw std::runtime_error(
            "Cannot present while a frame is being recorded."
        );
    }

    processAcquireCompletions();

    if (window.wasResized())
    {
        recreateSwapchain();
        return false;
    }

    auto findNewestCompletedFrame = [this]() -> int32_t
        {
            const uint64_t completedValue =
                queue.getCompletedValue();

            int32_t selectedIndex = -1;
            uint64_t selectedSequence = 0;

            for (uint32_t i = 0; i < pendingFrames.size(); ++i)
            {
                const PendingFrame& pending = pendingFrames[i];

                if (pending.sequence <= lastPresentedSequence)
                    continue;

                if (pending.renderValue > completedValue)
                    continue;

                const VulkanFrameData& frame =
                    *frames[pending.frameIndex];

                if (frame.getLastUseTimelineValue() > completedValue)
                    continue;

                if (pending.sequence > selectedSequence)
                {
                    selectedSequence = pending.sequence;
                    selectedIndex = static_cast<int32_t>(i);
                }
            }

            return selectedIndex;
        };

    int32_t selectedIndex = findNewestCompletedFrame();

    if (selectedIndex < 0)
        return false;

    // ------------------------------------------------------------
    // 1. Make sure the current frame slot is reusable.
    // ------------------------------------------------------------

    if (!sync.isFrameReady())
        return false;

    const uint32_t frameSlot = sync.getCurrentFrame();

    // An acquisition fence cannot be reset while its previous
    // acquisition is still pending.
    AcquireRecord& acquireRecord = acquireRecords[frameSlot];

    if (acquireRecord.pending)
        return false;

    selectedIndex = findNewestCompletedFrame();

    if (selectedIndex < 0)
        return false;

    PendingFrame selected = pendingFrames[selectedIndex];

    // ------------------------------------------------------------
    // 2. Acquire an image, using an acquisition fence.
    // ------------------------------------------------------------

    sync.resetAcquireFence(frameSlot);

    VkResult acquireResult = swapchain.acquireNextImage(
        sync.getImageAvailableSemaphore(),
        sync.getAcquireFence(frameSlot),
        acquiredImageIndex
    );

    if (acquireResult == VK_ERROR_OUT_OF_DATE_KHR)
    {
        recreateSwapchain();
        return false;
    }

    if (acquireResult != VK_SUCCESS &&
        acquireResult != VK_SUBOPTIMAL_KHR)
    {
        throw std::runtime_error(
            "Failed to acquire swapchain image: " +
            std::to_string(acquireResult)
        );
    }

    recreateAfterPresent =
        acquireResult == VK_SUBOPTIMAL_KHR;

    // Record this acquisition. Its fence will be polled later.
    acquireRecord.pending = true;
    acquireRecord.imageIndex = acquiredImageIndex;
    acquireRecord.swapchainGeneration = swapchainGeneration;

    acquireRecord.completesFirstPresentation =
        firstPresentationPending &&
        acquiredImageIndex == firstPresentedImageIndex;

    // Once associated with an acquisition, the marker must not
    // be associated with another acquisition.
    if (acquireRecord.completesFirstPresentation)
        firstPresentationPending = false;

    // Wait for previous GPU work using this image.
    sync.waitForImage(acquiredImageIndex);

    selectedIndex = findNewestCompletedFrame();

    if (selectedIndex >= 0)
        selected = pendingFrames[selectedIndex];

    VulkanFrameData& frame =
        *frames[selected.frameIndex];

    // ------------------------------------------------------------
    // 3. Record the presentation blit.
    // ------------------------------------------------------------

    frame.beginPresentation();

    VulkanCommandBuffer& presentCommandBuffer =
        frame.getPresentCommandBuffer();

    presentCommandBuffer.blitToSwapchainImage(
        frame.getRenderTarget(),
        swapchain.getImages()[acquiredImageIndex],
        swapchain.getExtent()
    );

    frame.endPresentation();

    // ------------------------------------------------------------
    // 4. Submit the blit.
    // ------------------------------------------------------------

    sync.resetFrameFence();

    VkSemaphore renderFinishedSemaphore =
        sync.getRenderFinishedSemaphore(acquiredImageIndex);

    queue.submit(
        presentCommandBuffer,
        {
            sync.getImageAvailableSemaphore()
        },
        {
            VK_PIPELINE_STAGE_TRANSFER_BIT
        },
        {
            renderFinishedSemaphore
        },
        sync.getInFlightFence()
    );

    const uint64_t presentValue =
        queue.getLastSubmittedValue();

    frame.markUsed(presentValue);

    sync.markImageInFlight(acquiredImageIndex);

    // ------------------------------------------------------------
    // 5. Queue presentation.
    // ------------------------------------------------------------

    VkSwapchainKHR swapchainHandle =
        swapchain.getHandle();

    VkPresentInfoKHR presentInfo{};
    presentInfo.sType =
        VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;

    presentInfo.waitSemaphoreCount = 1;
    presentInfo.pWaitSemaphores =
        &renderFinishedSemaphore;

    presentInfo.swapchainCount = 1;
    presentInfo.pSwapchains = &swapchainHandle;

    presentInfo.pImageIndices = &acquiredImageIndex;

    const VkResult presentResult = vkQueuePresentKHR(
        context.getPresentQueue(),
        &presentInfo
    );

    sync.advanceFrame();

    // ------------------------------------------------------------
    // 6. Handle presentation result.
    // ------------------------------------------------------------

    if (presentResult == VK_ERROR_OUT_OF_DATE_KHR)
    {
        recreateSwapchain();
        return false;
    }

    if (presentResult != VK_SUCCESS &&
        presentResult != VK_SUBOPTIMAL_KHR)
    {
        throw std::runtime_error(
            "Failed to present swapchain image: " +
            std::to_string(presentResult)
        );
    }

    // The first accepted presentation on a newly created
    // swapchain becomes our retirement synchronization marker.
    if (!firstPresentationPending)
    {
        firstPresentedImageIndex = acquiredImageIndex;
        firstPresentationPending = true;
        hasPresentedOnCurrentSwapchain = true;
    }

    lastPresentedSequence = selected.sequence;

    pendingFrames.erase(
        std::remove_if(
            pendingFrames.begin(),
            pendingFrames.end(),
            [this](const PendingFrame& pending)
            {
                return pending.sequence <= lastPresentedSequence;
            }
        ),
        pendingFrames.end()
    );

    if (presentResult == VK_SUBOPTIMAL_KHR ||
        recreateAfterPresent ||
        window.wasResized())
    {
        recreateAfterPresent = false;
        recreateSwapchain();
    }

    return true;
}


void VulkanPresenter::recreateSwapchain()
{
    // ------------------------------------------------------------
    // 1. Wait until the window has a valid framebuffer size.
    // ------------------------------------------------------------

    int width = 0;
    int height = 0;

    window.getFramebufferSize(width, height);

    while ((width == 0 || height == 0) &&
        !window.shouldClose())
    {
        window.waitEvents();
        window.getFramebufferSize(width, height);
    }

    if (window.shouldClose())
        return;

    // ------------------------------------------------------------
    // 2. Wait for all graphics submissions to finish.
    // ------------------------------------------------------------

    const uint64_t lastSubmittedValue =
        queue.getLastSubmittedValue();

    if (lastSubmittedValue > queue.getCompletedValue())
    {
        queue.waitForValue(lastSubmittedValue);
    }

    // All submitted rendering work has completed.
    // Discard frames that belong to the previous swapchain generation.
    pendingFrames.clear();

    // ------------------------------------------------------------
    // 3. Recreate the swapchain.
    // ------------------------------------------------------------

    const VkSwapchainKHR oldSwapchain = swapchain.recreate();

    if (oldSwapchain != VK_NULL_HANDLE)
    {
        retiredSwapchains.push_back({
            oldSwapchain,
            {}
            });
    }

    // ------------------------------------------------------------
    // 4. Recreate swapchain synchronization resources.
    // ------------------------------------------------------------

    std::vector<VkSemaphore> oldSemaphores =
        sync.recreateSwapchainResources(
            swapchain.getImageCount()
        );

    if (oldSwapchain != VK_NULL_HANDLE)
    {
        // Keep old presentation semaphores alive alongside
        // their old swapchain until presentation retirement.
        retiredSwapchains.back().renderFinishedSemaphores =
            std::move(oldSemaphores);
    }
    else
    {
        // Defensive cleanup if there is no previous swapchain.
        for (VkSemaphore semaphore : oldSemaphores)
        {
            if (semaphore != VK_NULL_HANDLE)
            {
                vkDestroySemaphore(
                    context.getDevice(),
                    semaphore,
                    nullptr
                );
            }
        }
    }

    // ------------------------------------------------------------
    // 5. Resize every frame's offscreen render target.
    // ------------------------------------------------------------

    const VkExtent2D extent = swapchain.getExtent();

    if (extent.width == 0 || extent.height == 0)
    {
        throw std::runtime_error(
            "Recreated swapchain has an invalid extent."
        );
    }

    for (auto& frame : frames)
    {
        frame->resizeRenderTarget(
            extent.width,
            extent.height
        );
    }

    // ------------------------------------------------------------
    // 6. Reset swapchain generation tracking.
    // ------------------------------------------------------------

    ++swapchainGeneration;

    firstPresentationPending = false;
    hasPresentedOnCurrentSwapchain = false;
    firstPresentedImageIndex = 0;

    window.resetResizedFlag();
}
