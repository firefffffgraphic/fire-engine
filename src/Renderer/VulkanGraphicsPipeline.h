
#pragma once

#include <vulkan/vulkan.h>
#include <string>

class VulkanContext;

class VulkanGraphicsPipeline
{
public:
    VulkanGraphicsPipeline(
        VulkanContext& context,
        VkFormat colorFormat,
        VkFormat depthFormat,
        VkDescriptorSetLayout descriptorSetLayout,
        const std::string& vertexShaderPath,
        const std::string& fragmentShaderPath
    );

    ~VulkanGraphicsPipeline();

    VulkanGraphicsPipeline(const VulkanGraphicsPipeline&) = delete;
    VulkanGraphicsPipeline& operator=(const VulkanGraphicsPipeline&) = delete;

    VkPipeline getHandle() const;
    VkPipelineLayout getLayout() const;

private:
    VkShaderModule createShaderModule(
        const std::string& path
    );

    void createPipeline(
        VkShaderModule vertexShader,
        VkShaderModule fragmentShader,
        VkFormat colorFormat,
        VkFormat depthFormat,
        VkDescriptorSetLayout descriptorSetLayout
    );

    VulkanContext& context;

    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
};
