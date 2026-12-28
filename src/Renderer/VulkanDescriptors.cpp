#include "VulkanDescriptors.h"
#include "VulkanContext.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

VulkanDescriptors::VulkanDescriptors(
    VulkanContext& context,
    uint32_t requestedCapacity
)
    : context(context)
{
    if (requestedCapacity == 0)
        throw std::invalid_argument("Bindless descriptor capacity cannot be zero.");

    capacity = chooseCapacity(requestedCapacity);

    try
    {
        createDescriptorSetLayout();
        createDescriptorPoolAndSet();

        slotStates.assign(capacity, SlotState::Free);
        freeSlots.reserve(capacity);

        // Pop from the back; every descriptor index is initially available.
        for (uint32_t i = capacity; i > 0; --i)
            freeSlots.push_back(i - 1);
    }
    catch (...)
    {
        if (descriptorPool != VK_NULL_HANDLE)
            vkDestroyDescriptorPool(context.getDevice(), descriptorPool, nullptr);
        if (descriptorSetLayout != VK_NULL_HANDLE)
            vkDestroyDescriptorSetLayout(context.getDevice(), descriptorSetLayout, nullptr);
        descriptorPool = VK_NULL_HANDLE;
        descriptorSetLayout = VK_NULL_HANDLE;
        throw;
    }
}

VulkanDescriptors::~VulkanDescriptors()
{
    VkDevice device = context.getDevice();

    // The global set may still be referenced by submitted command buffers.
    // Descriptor-pool destruction is a shutdown operation, so make it safe
    // even when the application exits with frames still in flight.
    if (device != VK_NULL_HANDLE)
        vkDeviceWaitIdle(device);

    if (descriptorPool != VK_NULL_HANDLE)
        vkDestroyDescriptorPool(device, descriptorPool, nullptr);

    if (descriptorSetLayout != VK_NULL_HANDLE)
        vkDestroyDescriptorSetLayout(device, descriptorSetLayout, nullptr);
}

uint32_t VulkanDescriptors::chooseCapacity(uint32_t requestedCapacity) const
{
    VkPhysicalDeviceVulkan12Properties properties12{};
    properties12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;

    VkPhysicalDeviceProperties2 properties{};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties.pNext = &properties12;

    vkGetPhysicalDeviceProperties2(
        context.getPhysicalDevice(),
        &properties
    );

    // A combined image sampler consumes both a sampled-image and a sampler
    // descriptor, so respect both sets of update-after-bind limits. These
    // limits are provided by VkPhysicalDeviceVulkan12Properties.
    uint64_t supported = requestedCapacity;
    supported = std::min<uint64_t>(supported,
        properties12.maxUpdateAfterBindDescriptorsInAllPools);
    supported = std::min<uint64_t>(supported,
        properties12.maxDescriptorSetUpdateAfterBindSampledImages);
    supported = std::min<uint64_t>(supported,
        properties12.maxPerStageDescriptorUpdateAfterBindSampledImages);
    supported = std::min<uint64_t>(supported,
        properties12.maxDescriptorSetUpdateAfterBindSamplers);
    supported = std::min<uint64_t>(supported,
        properties12.maxPerStageDescriptorUpdateAfterBindSamplers);
    supported = std::min<uint64_t>(supported,
        properties12.maxPerStageUpdateAfterBindResources);

    if (supported == 0)
        throw std::runtime_error(
            "The selected GPU does not support an update-after-bind sampled-image descriptor."
        );

    if (supported < requestedCapacity)
    {
        // Capacity is clamped to the selected device's actual limits.
        // The user can query getCapacity() to see the resulting value.
    }

    return static_cast<uint32_t>(supported);
}

void VulkanDescriptors::createDescriptorSetLayout()
{
    VkDescriptorSetLayoutBinding bindings[5]{};

    // Binding 0: Existing bindless 2D textures.
    bindings[0].binding = 0;
    bindings[0].descriptorType =
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[0].descriptorCount = capacity;
    bindings[0].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    // Binding 1: GPU material array.
    bindings[1].binding = 1;
    bindings[1].descriptorType =
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    // Binding 2: Diffuse irradiance cubemap.
    bindings[2].binding = 2;
    bindings[2].descriptorType =
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[2].descriptorCount = 1;
    bindings[2].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    // Binding 3: Prefiltered specular cubemap.
    bindings[3].binding = 3;
    bindings[3].descriptorType =
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[3].descriptorCount = 1;
    bindings[3].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    // Binding 4: BRDF integration LUT.
    bindings[4].binding = 4;
    bindings[4].descriptorType =
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[4].descriptorCount = 1;
    bindings[4].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorBindingFlags bindingFlags[5]{};

    bindingFlags[0] =
        VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
        VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;

    VkDescriptorSetLayoutBindingFlagsCreateInfo bindingFlagsInfo{};
    bindingFlagsInfo.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
    bindingFlagsInfo.bindingCount = 5;
    bindingFlagsInfo.pBindingFlags = bindingFlags;

    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.pNext = &bindingFlagsInfo;
    layoutInfo.flags =
        VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    layoutInfo.bindingCount = 5;
    layoutInfo.pBindings = bindings;

    const VkResult result = vkCreateDescriptorSetLayout(
        context.getDevice(),
        &layoutInfo,
        nullptr,
        &descriptorSetLayout
    );

    if (result != VK_SUCCESS)
        throw std::runtime_error(
            "Failed to create bindless descriptor set layout. VkResult: " +
            std::to_string(result)
        );
}

void VulkanDescriptors::createDescriptorPoolAndSet()
{
    VkDescriptorPoolSize poolSizes[2]{};

    poolSizes[0].type =
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    poolSizes[0].descriptorCount = capacity + 3;

    poolSizes[1].type =
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSizes[1].descriptorCount = 1;

    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.flags =
        VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
    poolInfo.maxSets = 1;
    poolInfo.poolSizeCount = 2;
    poolInfo.pPoolSizes = poolSizes;

    VkResult result = vkCreateDescriptorPool(
        context.getDevice(),
        &poolInfo,
        nullptr,
        &descriptorPool
    );

    if (result != VK_SUCCESS)
        throw std::runtime_error(
            "Failed to create bindless descriptor pool. VkResult: " +
            std::to_string(result)
        );

    VkDescriptorSetAllocateInfo allocationInfo{};
    allocationInfo.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocationInfo.descriptorPool = descriptorPool;
    allocationInfo.descriptorSetCount = 1;
    allocationInfo.pSetLayouts = &descriptorSetLayout;

    result = vkAllocateDescriptorSets(
        context.getDevice(),
        &allocationInfo,
        &descriptorSet
    );

    if (result != VK_SUCCESS)
        throw std::runtime_error(
            "Failed to allocate bindless descriptor set. VkResult: " +
            std::to_string(result)
        );
}

void VulkanDescriptors::setMaterialBuffer(
    const VkDescriptorBufferInfo& bufferInfo)
{
    if (bufferInfo.buffer == VK_NULL_HANDLE ||
        bufferInfo.range == 0)
    {
        throw std::invalid_argument(
            "Invalid material storage buffer."
        );
    }

    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = descriptorSet;
    write.dstBinding = 1;
    write.dstArrayElement = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &bufferInfo;

    vkUpdateDescriptorSets(
        context.getDevice(),
        1,
        &write,
        0,
        nullptr
    );
}

uint32_t VulkanDescriptors::addTexture(VkImageView view, VkSampler sampler)
{
    if (view == VK_NULL_HANDLE || sampler == VK_NULL_HANDLE)
        throw std::invalid_argument(
            "addTexture requires a valid image view and sampler."
        );

    if (freeSlots.empty())
        throw std::runtime_error("Bindless texture descriptor array is full.");

    const uint32_t index = freeSlots.back();
    freeSlots.pop_back();

    VkDescriptorImageInfo imageInfo{};
    imageInfo.sampler = sampler;
    imageInfo.imageView = view;
    imageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = descriptorSet;
    write.dstBinding = 0;
    write.dstArrayElement = index;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write.pImageInfo = &imageInfo;

    vkUpdateDescriptorSets(
        context.getDevice(),
        1,
        &write,
        0,
        nullptr
    );

    slotStates[index] = SlotState::Live;
    return index;
}

void VulkanDescriptors::setIBLTextures(
    VkImageView irradianceView,
    VkSampler irradianceSampler,
    VkImageView prefilteredView,
    VkSampler prefilteredSampler,
    VkImageView brdfLUTView,
    VkSampler brdfLUTSampler)
{
    if (irradianceView == VK_NULL_HANDLE ||
        irradianceSampler == VK_NULL_HANDLE ||
        prefilteredView == VK_NULL_HANDLE ||
        prefilteredSampler == VK_NULL_HANDLE ||
        brdfLUTView == VK_NULL_HANDLE ||
        brdfLUTSampler == VK_NULL_HANDLE)
    {
        throw std::invalid_argument(
            "setIBLTextures requires valid image views and samplers."
        );
    }

    VkDescriptorImageInfo imageInfos[3]{};

    imageInfos[0].sampler = irradianceSampler;
    imageInfos[0].imageView = irradianceView;
    imageInfos[0].imageLayout =
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    imageInfos[1].sampler = prefilteredSampler;
    imageInfos[1].imageView = prefilteredView;
    imageInfos[1].imageLayout =
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    imageInfos[2].sampler = brdfLUTSampler;
    imageInfos[2].imageView = brdfLUTView;
    imageInfos[2].imageLayout =
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkWriteDescriptorSet writes[3]{};

    for (uint32_t i = 0; i < 3; ++i)
    {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = descriptorSet;
        writes[i].dstBinding = i + 2;
        writes[i].dstArrayElement = 0;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType =
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[i].pImageInfo = &imageInfos[i];
    }

    vkUpdateDescriptorSets(
        context.getDevice(),
        3,
        writes,
        0,
        nullptr
    );
}

void VulkanDescriptors::removeTexture(uint32_t index, uint64_t retireValue)
{
    if (index >= capacity)
        throw std::out_of_range("Texture descriptor index is out of range.");

    if (slotStates[index] != SlotState::Live)
        throw std::runtime_error(
            "Texture descriptor slot is not live or has already been retired."
        );

    if (retireValue == 0)
    {
        slotStates[index] = SlotState::Free;
        freeSlots.push_back(index);
        return;
    }

    slotStates[index] = SlotState::Retiring;
    retiredSlots.push_back({ index, retireValue });
}

void VulkanDescriptors::collectGarbage(uint64_t completedValue)
{
    for (size_t i = retiredSlots.size(); i > 0; --i)
    {
        const RetiredSlot retired = retiredSlots[i - 1];

        if (retired.retireValue <= completedValue)
        {
            slotStates[retired.index] = SlotState::Free;
            freeSlots.push_back(retired.index);
            retiredSlots.erase(retiredSlots.begin() + (i - 1));
        }
    }
}

void VulkanDescriptors::bind(
    VkCommandBuffer commandBuffer,
    VkPipelineLayout pipelineLayout,
    VkPipelineBindPoint bindPoint
) const
{
    if (commandBuffer == VK_NULL_HANDLE || pipelineLayout == VK_NULL_HANDLE)
        throw std::invalid_argument("Cannot bind descriptors with a null command buffer or pipeline layout.");

    vkCmdBindDescriptorSets(
        commandBuffer,
        bindPoint,
        pipelineLayout,
        0,
        1,
        &descriptorSet,
        0,
        nullptr
    );
}
