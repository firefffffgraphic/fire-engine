
#include "VulkanSampler.h"

#include "VulkanContext.h"

#include <stdexcept>
#include <string>

VulkanSampler::VulkanSampler(
    VulkanContext& context,
    const VkSamplerCreateInfo& createInfo
)
    : context(&context)
{
    VkSamplerCreateInfo info = createInfo;
    info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;

    const VkResult result = vkCreateSampler(
        context.getDevice(),
        &info,
        nullptr,
        &sampler
    );

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "Failed to create Vulkan sampler. VkResult: " +
            std::to_string(result)
        );
    }
}

VulkanSampler::~VulkanSampler()
{
    destroy();
}

VulkanSampler::VulkanSampler(VulkanSampler&& other) noexcept
    : context(other.context),
    sampler(other.sampler)
{
    other.context = nullptr;
    other.sampler = VK_NULL_HANDLE;
}

VulkanSampler& VulkanSampler::operator=(
    VulkanSampler&& other
    ) noexcept
{
    if (this == &other)
        return *this;

    destroy();

    context = other.context;
    sampler = other.sampler;

    other.context = nullptr;
    other.sampler = VK_NULL_HANDLE;

    return *this;
}

VkSampler VulkanSampler::release() noexcept
{
    VkSampler result = sampler;

    sampler = VK_NULL_HANDLE;
    context = nullptr;

    return result;
}

void VulkanSampler::destroy() noexcept
{
    if (sampler != VK_NULL_HANDLE && context != nullptr)
    {
        vkDestroySampler(
            context->getDevice(),
            sampler,
            nullptr
        );
    }

    sampler = VK_NULL_HANDLE;
    context = nullptr;
}
