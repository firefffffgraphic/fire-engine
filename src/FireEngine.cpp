#include "FireEngine.h"

#include "Renderer/VulkanWindow.h"
#include "Renderer/VulkanContext.h"
#include "Renderer/VulkanSwapchain.h"
#include "Renderer/VulkanSync.h"
#include "Renderer/VulkanFrameData.h"
#include "Renderer/VulkanQueue.h"
#include "Renderer/VulkanUploadContext.h"
#include "Renderer/VulkanPresenter.h"

#include <vulkan/vulkan.h>

#include <stdexcept>
#include <utility>

FireEngine::FireEngine(const FireEngineConfig& config)
    : config(config)
{
}

FireEngine::~FireEngine()
{
    shutdown();
}


void FireEngine::initialize()
{
    if (initialized)
        throw std::runtime_error("FireEngine is already initialized.");

    if (config.window.width == 0 || config.window.height == 0)
        throw std::invalid_argument("Window dimensions cannot be zero.");

    if (config.renderer.framesInFlight == 0)
        throw std::invalid_argument("framesInFlight must be greater than zero.");

    if (config.uploadFramesInFlight == 0)
        throw std::invalid_argument("uploadFramesInFlight must be greater than zero.");

    try
    {
        window = std::make_unique<VulkanWindow>(
            static_cast<int>(config.window.width),
            static_cast<int>(config.window.height),
            config.window.title
        );

        context = std::make_unique<VulkanContext>(*window);

        swapchain = std::make_unique<VulkanSwapchain>(
            *context,
            *window,
            config.renderer.vsync
        );

        // Use the actual swapchain dimensions, not the requested
        // window dimensions. These can differ due to DPI scaling
        // or surface capabilities.
        const VkExtent2D swapchainExtent = swapchain->getExtent();

        if (swapchainExtent.width == 0 || swapchainExtent.height == 0)
        {
            throw std::runtime_error(
                "Swapchain was created with an invalid extent."
            );
        }

        sync = std::make_unique<VulkanSync>(
            *context,
            config.renderer.framesInFlight,
            swapchain->getImageCount()
        );

        frames.reserve(config.renderer.framesInFlight);

        for (uint32_t i = 0;
            i < config.renderer.framesInFlight;
            ++i)
        {
            frames.push_back(
                std::make_unique<VulkanFrameData>(
                    *context,
                    swapchainExtent.width,
                    swapchainExtent.height,
                    config.dynamicVertexBufferSize,
                    config.dynamicIndexBufferSize
                )
            );
        }

        queue = std::make_unique<VulkanQueue>(*context);

        uploadContext = std::make_unique<VulkanUploadContext>(
            *context,
            *queue,
            config.uploadFramesInFlight
        );

        presenter = std::make_unique<VulkanPresenter>(
            *context,
            *window,
            *swapchain,
            *sync,
            frames,
            *queue
        );

        initialized = true;
    }
    catch (...)
    {
        shutdown();
        throw;
    }
}

void FireEngine::shutdown()
{
    if (context && context->getDevice() != VK_NULL_HANDLE)
    {
        // Make teardown safe even when shutdown is called with work
        // still in flight. Normal frame submission remains asynchronous.
        vkDeviceWaitIdle(context->getDevice());
    }

    activeFrame = nullptr;

    presenter.reset();
    uploadContext.reset();

    if (context && queue)
    {
        context->collectGarbage(queue->getCompletedValue());
    }

    queue.reset();
    frames.clear();
    sync.reset();
    swapchain.reset();
    context.reset();
    window.reset();

    initialized = false;
}

void FireEngine::requireInitialized() const
{
    if (!initialized)
        throw std::runtime_error("FireEngine is not initialized.");
}

bool FireEngine::isInitialized() const
{
    return initialized;
}

bool FireEngine::isRunning() const
{
    return initialized && window && !window->shouldClose();
}

void FireEngine::pollEvents()
{
    requireInitialized();
    window->pollEvents();
}

VulkanFrameData* FireEngine::beginFrame()
{
    requireInitialized();

    if (activeFrame)
        throw std::runtime_error("beginFrame called while another frame is active.");

    window->pollEvents();

    if (window->shouldClose())
        return nullptr;

    // Present the newest completed render, if one is available.
    lastFramePresented = presenter->presentLatestCompletedFrame();

    activeFrame = presenter->beginFrame();
    return activeFrame;
}

void FireEngine::endFrame()
{
    requireInitialized();

    if (!activeFrame)
        throw std::runtime_error("endFrame called without a successful beginFrame.");

    if (activeFrame->isRecording())
        activeFrame->end();

    presenter->submitFrame();
    activeFrame = nullptr;

    context->collectGarbage(queue->getCompletedValue());
}

bool FireEngine::present()
{
    requireInitialized();

    if (activeFrame)
        throw std::runtime_error("Cannot present while a frame is being recorded.");

    return presenter->presentLatestCompletedFrame();
}

VulkanWindow& FireEngine::getWindow()
{
    requireInitialized();
    return *window;
}

VulkanContext& FireEngine::getContext()
{
    requireInitialized();
    return *context;
}

VulkanSwapchain& FireEngine::getSwapchain()
{
    requireInitialized();
    return *swapchain;
}

VulkanSync& FireEngine::getSync()
{
    requireInitialized();
    return *sync;
}

VulkanQueue& FireEngine::getGraphicsQueue()
{
    requireInitialized();
    return *queue;
}

VulkanUploadContext& FireEngine::getUploadContext()
{
    requireInitialized();
    return *uploadContext;
}

VulkanPresenter& FireEngine::getPresenter()
{
    requireInitialized();
    return *presenter;
}

std::vector<std::unique_ptr<VulkanFrameData>>& FireEngine::getFrames()
{
    requireInitialized();
    return frames;
}

const FireEngineConfig& FireEngine::getConfig() const
{
    return config;
}
bool FireEngine::wasLastFramePresented() const
{
    return lastFramePresented;
}