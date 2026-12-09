
#pragma once

#include <vulkan/vulkan.h>
#include <VkBootstrap.h>
#include <vk_mem_alloc.h>

#include <memory>
#include <vector>
#include <cstdint>
#include <cstddef>
#include <functional>

class VulkanWindow;
class VulkanAllocator;

class VulkanContext
{
public:
    explicit VulkanContext(VulkanWindow& window);
    ~VulkanContext();

    VulkanContext(const VulkanContext&) = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;

    VkInstance getInstance() const;
    VkPhysicalDevice getPhysicalDevice() const;
    VkDevice getDevice() const;
    VkSurfaceKHR getSurface() const;

    VkQueue getGraphicsQueue() const;
    VkQueue getPresentQueue() const;

    uint32_t getGraphicsQueueFamily() const;
    uint32_t getPresentQueueFamily() const;

    VulkanAllocator& getAllocator();

    // --------------------------------------------------
    // Deferred Resource Destruction
    // --------------------------------------------------

    // Add any Vulkan resource cleanup operation to the queue.
    void deferDeletion(
        uint64_t retireValue,
        std::function<void()> destroyFunction
    );


    // Execute cleanup operations whose timeline values completed.
    void collectGarbage(uint64_t completedValue);

    // Number of pending cleanup operations.
    size_t getPendingDeletionCount() const;

private:
    struct PendingDeletion
    {
        uint64_t retireValue = 0;
        std::function<void()> destroyFunction;
    };

    void initialize(VulkanWindow& window);
    void cleanup();

    void destroyPendingDeletions();

private:
    vkb::Instance instance{};
    vkb::PhysicalDevice physicalDevice{};
    vkb::Device device{};

    std::unique_ptr<VulkanAllocator> allocator;

    VkSurfaceKHR surface = VK_NULL_HANDLE;

    VkQueue graphicsQueue = VK_NULL_HANDLE;
    VkQueue presentQueue = VK_NULL_HANDLE;

    uint32_t graphicsQueueFamily = 0;
    uint32_t presentQueueFamily = 0;

    std::vector<PendingDeletion> pendingDeletions;
};
