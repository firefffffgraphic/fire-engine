#pragma once

#include "FireEngineConfig.h"

#include <memory>
#include <vector>

class VulkanWindow;
class VulkanContext;
class VulkanSwapchain;
class VulkanSync;
class VulkanFrameData;
class VulkanQueue;
class VulkanUploadContext;
class VulkanPresenter;

// Owns the core window/Vulkan infrastructure.
// Application resources such as pipelines, meshes and materials remain
// owned by the application.
class FireEngine
{
public:
    explicit FireEngine(const FireEngineConfig& config = {});
    ~FireEngine();

    FireEngine(const FireEngine&) = delete;
    FireEngine& operator=(const FireEngine&) = delete;
    FireEngine(FireEngine&&) = delete;
    FireEngine& operator=(FireEngine&&) = delete;

    void initialize();
    void shutdown();

    bool isInitialized() const;
    bool isRunning() const;

    void pollEvents();

    // Returns nullptr when no frame slot is currently available.
    // A returned frame has its render command buffer recording.
    VulkanFrameData* beginFrame();

    // Ends recording if necessary and submits the active frame.
    // Presentation is attempted at the beginning of the next frame,
    // or explicitly through present().
    void endFrame();
    bool present();

    bool wasLastFramePresented() const;

    VulkanWindow& getWindow();
    VulkanContext& getContext();
    VulkanSwapchain& getSwapchain();
    VulkanSync& getSync();
    VulkanQueue& getGraphicsQueue();
    VulkanUploadContext& getUploadContext();
    VulkanPresenter& getPresenter();
    std::vector<std::unique_ptr<VulkanFrameData>>& getFrames();

    const FireEngineConfig& getConfig() const;

private:
    void requireInitialized() const;

    FireEngineConfig config;
    bool lastFramePresented = false;
    // Keep this declaration order. Destruction is in reverse order:
    // presenter, upload context, queue, frames, sync, swapchain,
    // context, then window.
    std::unique_ptr<VulkanWindow> window;
    std::unique_ptr<VulkanContext> context;
    std::unique_ptr<VulkanSwapchain> swapchain;
    std::unique_ptr<VulkanSync> sync;
    std::vector<std::unique_ptr<VulkanFrameData>> frames;
    std::unique_ptr<VulkanQueue> queue;
    std::unique_ptr<VulkanUploadContext> uploadContext;
    std::unique_ptr<VulkanPresenter> presenter;

    VulkanFrameData* activeFrame = nullptr;
    bool initialized = false;
};
