
#include "VulkanContext.h"
#include "VulkanWindow.h"
#include "VulkanAllocator.h"

#include <GLFW/glfw3.h>

#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

VulkanContext::VulkanContext(VulkanWindow& window)
{
    try
    {
        initialize(window);
    }
    catch (...)
    {
        cleanup();
        throw;
    }
}

VulkanContext::~VulkanContext()
{
    cleanup();
}

void VulkanContext::initialize(VulkanWindow& window)
{
    // --------------------------------------------------
    // 1. Create Vulkan Instance
    // --------------------------------------------------

    vkb::InstanceBuilder instanceBuilder;

    instanceBuilder
        .set_app_name("FireEngine")
        .set_engine_name("FireEngine")
        .require_api_version(1, 3, 0);

#ifndef NDEBUG
    instanceBuilder
        .request_validation_layers()
        .use_default_debug_messenger()
        .add_validation_feature_enable(
            VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT
        );
#endif

    auto instanceResult = instanceBuilder.build();

    if (!instanceResult)
    {
        throw std::runtime_error(
            "Failed to create Vulkan instance: " +
            instanceResult.error().message()
        );
    }

    instance = instanceResult.value();

    std::cout << "Vulkan instance created!\n";

    // --------------------------------------------------
    // 2. Create GLFW Vulkan Surface
    // --------------------------------------------------

    VkResult surfaceResult = glfwCreateWindowSurface(
        instance.instance,
        window.getHandle(),
        nullptr,
        &surface
    );

    if (surfaceResult != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to create Vulkan surface. VkResult: " +
            std::to_string(surfaceResult)
        );
    }

    std::cout << "Vulkan surface created!\n";

    // --------------------------------------------------
    // 3. Select Physical Device
    // --------------------------------------------------

    // Core Vulkan 1.0 features. Buffer device addresses are 64-bit in
    // shaders, so shaderInt64 must also be enabled.
    VkPhysicalDeviceFeatures enabledFeatures{};
    enabledFeatures.shaderInt64 = VK_TRUE;
    enabledFeatures.samplerAnisotropy = VK_TRUE;

    VkPhysicalDeviceVulkan12Features features12{};

    features12.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;

    features12.timelineSemaphore = VK_TRUE;
    features12.bufferDeviceAddress = VK_TRUE;

    // Bindless sampled-image descriptor array support.
    features12.descriptorIndexing = VK_TRUE;
    features12.runtimeDescriptorArray = VK_TRUE;
    features12.descriptorBindingPartiallyBound = VK_TRUE;
    features12.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
    features12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;

    VkPhysicalDeviceVulkan13Features features13{};

    features13.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;

    features13.dynamicRendering = VK_TRUE;
    features13.synchronization2 = VK_TRUE;

    vkb::PhysicalDeviceSelector deviceSelector{ instance };

    auto physicalDeviceResult = deviceSelector
        .set_surface(surface)
        .set_minimum_version(1, 3)
        .set_required_features(enabledFeatures)
        .set_required_features_13(features13)
        .set_required_features_12(features12)
        .select();

    if (!physicalDeviceResult)
    {
        throw std::runtime_error(
            "Failed to select a GPU with Vulkan 1.3 support: " +
            physicalDeviceResult.error().message()
        );
    }

    physicalDevice = physicalDeviceResult.value();

    std::cout << "Selected GPU: "
        << physicalDevice.properties.deviceName
        << '\n';

    // --------------------------------------------------
    // 4. Create Logical Device
    // --------------------------------------------------

    vkb::DeviceBuilder deviceBuilder{ physicalDevice };

    auto deviceResult = deviceBuilder.build();

    if (!deviceResult)
    {
        throw std::runtime_error(
            "Failed to create logical device: " +
            deviceResult.error().message()
        );
    }

    device = deviceResult.value();

    std::cout << "Logical device created!\n";

    // --------------------------------------------------
    // 5. Get Graphics Queue
    // --------------------------------------------------

    auto graphicsQueueResult =
        device.get_queue(vkb::QueueType::graphics);

    if (!graphicsQueueResult)
    {
        throw std::runtime_error(
            "Failed to get graphics queue: " +
            graphicsQueueResult.error().message()
        );
    }

    graphicsQueue = graphicsQueueResult.value();

    // --------------------------------------------------
    // 6. Get Presentation Queue
    // --------------------------------------------------

    auto presentQueueResult =
        device.get_queue(vkb::QueueType::present);

    if (!presentQueueResult)
    {
        throw std::runtime_error(
            "Failed to get presentation queue: " +
            presentQueueResult.error().message()
        );
    }

    presentQueue = presentQueueResult.value();

    // --------------------------------------------------
    // 7. Get Queue Family Indices
    // --------------------------------------------------

    auto graphicsIndexResult =
        device.get_queue_index(vkb::QueueType::graphics);

    if (!graphicsIndexResult)
    {
        throw std::runtime_error(
            "Failed to get graphics queue family index!"
        );
    }

    graphicsQueueFamily = graphicsIndexResult.value();

    auto presentIndexResult =
        device.get_queue_index(vkb::QueueType::present);

    if (!presentIndexResult)
    {
        throw std::runtime_error(
            "Failed to get present queue family index!"
        );
    }

    presentQueueFamily = presentIndexResult.value();

    std::cout << "Graphics queue family: "
        << graphicsQueueFamily << '\n';

    std::cout << "Present queue family: "
        << presentQueueFamily << '\n';

    // --------------------------------------------------
    // 8. Create VMA Allocator
    // --------------------------------------------------

    allocator = std::make_unique<VulkanAllocator>(*this);

    std::cout << "Vulkan allocator created!\n";
    std::cout << "VulkanContext initialized successfully!\n";
}

// --------------------------------------------------
// Cleanup
// --------------------------------------------------

void VulkanContext::cleanup()
{
    // Ensure all GPU work has completed before destroying
    // resources still waiting in the deletion queue.
    if (device.device != VK_NULL_HANDLE)
    {
        vkDeviceWaitIdle(device.device);
    }

    destroyPendingDeletions();

    // VMA must be destroyed before the logical device.
    allocator.reset();

    if (device.device != VK_NULL_HANDLE)
    {
        vkb::destroy_device(device);
        device = {};
    }

    if (surface != VK_NULL_HANDLE &&
        instance.instance != VK_NULL_HANDLE)
    {
        vkb::destroy_surface(instance, surface);
        surface = VK_NULL_HANDLE;
    }

    if (instance.instance != VK_NULL_HANDLE)
    {
        vkb::destroy_instance(instance);
        instance = {};
    }

    graphicsQueue = VK_NULL_HANDLE;
    presentQueue = VK_NULL_HANDLE;
}

// --------------------------------------------------
// Generic Deferred Deletion
// --------------------------------------------------

void VulkanContext::deferDeletion(
    uint64_t retireValue,
    std::function<void()> destroyFunction
)
{
    if (!destroyFunction)
        return;

    // Resources never submitted to the GPU can be destroyed
    // immediately.
    if (retireValue == 0)
    {
        destroyFunction();
        return;
    }

    pendingDeletions.push_back({
        retireValue,
        std::move(destroyFunction)
        });
}



// --------------------------------------------------
// Garbage Collection
// --------------------------------------------------

void VulkanContext::collectGarbage(uint64_t completedValue)
{
    // Iterate backwards so resources enqueued together are
    // destroyed in reverse insertion order.
    for (size_t i = pendingDeletions.size(); i > 0; --i)
    {
        PendingDeletion& deletion = pendingDeletions[i - 1];

        if (deletion.retireValue <= completedValue)
        {
            deletion.destroyFunction();

            pendingDeletions.erase(
                pendingDeletions.begin() + (i - 1)
            );
        }
    }
}

size_t VulkanContext::getPendingDeletionCount() const
{
    return pendingDeletions.size();
}

// --------------------------------------------------
// Destroy All Remaining Pending Resources
// --------------------------------------------------

void VulkanContext::destroyPendingDeletions()
{
    // The device must be idle before calling this function.

    for (size_t i = pendingDeletions.size(); i > 0; --i)
    {
        PendingDeletion& deletion = pendingDeletions[i - 1];

        deletion.destroyFunction();
    }

    pendingDeletions.clear();
}

// --------------------------------------------------
// Getters
// --------------------------------------------------

VulkanAllocator& VulkanContext::getAllocator()
{
    return *allocator;
}

VkInstance VulkanContext::getInstance() const
{
    return instance.instance;
}

VkPhysicalDevice VulkanContext::getPhysicalDevice() const
{
    return physicalDevice.physical_device;
}

VkDevice VulkanContext::getDevice() const
{
    return device.device;
}

VkSurfaceKHR VulkanContext::getSurface() const
{
    return surface;
}

VkQueue VulkanContext::getGraphicsQueue() const
{
    return graphicsQueue;
}

VkQueue VulkanContext::getPresentQueue() const
{
    return presentQueue;
}

uint32_t VulkanContext::getGraphicsQueueFamily() const
{
    return graphicsQueueFamily;
}

uint32_t VulkanContext::getPresentQueueFamily() const
{
    return presentQueueFamily;
}
