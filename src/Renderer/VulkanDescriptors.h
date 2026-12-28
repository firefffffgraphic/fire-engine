#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <vector>

class VulkanContext;

// Owns one global bindless array of combined image samplers.
// Slots are not reusable until their retire timeline value has completed.
class VulkanDescriptors
{
public:
    explicit VulkanDescriptors(
        VulkanContext& context,
        uint32_t requestedCapacity = 4096
    );

    ~VulkanDescriptors();

    VulkanDescriptors(const VulkanDescriptors&) = delete;
    VulkanDescriptors& operator=(const VulkanDescriptors&) = delete;

    // Registers an image view and sampler and returns its array index.
    // The image must already be in VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
    // when it is accessed by a shader.
    uint32_t addTexture(VkImageView view, VkSampler sampler);

    void setMaterialBuffer(const VkDescriptorBufferInfo& bufferInfo);

    void setIBLTextures(
        VkImageView irradianceView,
        VkSampler irradianceSampler,
        VkImageView prefilteredView,
        VkSampler prefilteredSampler,
        VkImageView brdfLUTView,
        VkSampler brdfLUTSampler
    );

    // Retires a texture slot after the specified graphics timeline value.
    // Pass 0 if no submitted GPU work can reference this slot.
    void removeTexture(uint32_t index, uint64_t retireValue);

    // Makes slots whose retire values have completed available for reuse.
    void collectGarbage(uint64_t completedValue);

    VkDescriptorSetLayout getLayout() const { return descriptorSetLayout; }
    VkDescriptorSet getSet() const { return descriptorSet; }
    uint32_t getCapacity() const { return capacity; }

    void bind(
        VkCommandBuffer commandBuffer,
        VkPipelineLayout pipelineLayout,
        VkPipelineBindPoint bindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS
    ) const;

private:
    enum class SlotState : uint8_t
    {
        Free,
        Live,
        Retiring
    };

    struct RetiredSlot
    {
        uint32_t index = 0;
        uint64_t retireValue = 0;
    };

    void createDescriptorSetLayout();
    void createDescriptorPoolAndSet();
    uint32_t chooseCapacity(uint32_t requestedCapacity) const;

    VulkanContext& context;

    VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSet descriptorSet = VK_NULL_HANDLE;

    uint32_t capacity = 0;
    std::vector<SlotState> slotStates;
    std::vector<uint32_t> freeSlots;
    std::vector<RetiredSlot> retiredSlots;
};
