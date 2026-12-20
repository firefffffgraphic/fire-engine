
#pragma once

#include <vulkan/vulkan.h>

class VulkanContext;

// Generic Vulkan sampler wrapper.
// The caller provides the complete sampler configuration.
class VulkanSampler
{
public:
    VulkanSampler() = default;

    VulkanSampler(
        VulkanContext& context,
        const VkSamplerCreateInfo& createInfo
    );

    ~VulkanSampler();

    VulkanSampler(const VulkanSampler&) = delete;
    VulkanSampler& operator=(const VulkanSampler&) = delete;

    VulkanSampler(VulkanSampler&& other) noexcept;
    VulkanSampler& operator=(VulkanSampler&& other) noexcept;

    VkSampler getHandle() const { return sampler; }

    // Transfers ownership for timeline-deferred destruction.
    VkSampler release() noexcept;

private:
    void destroy() noexcept;

    VulkanContext* context = nullptr;
    VkSampler sampler = VK_NULL_HANDLE;
};
