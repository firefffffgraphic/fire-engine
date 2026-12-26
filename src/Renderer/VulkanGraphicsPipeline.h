#pragma once

#include "VulkanContext.h"

#include <vulkan/vulkan.h>

#include <string>

class VulkanGraphicsPipeline
{
public:
    VulkanGraphicsPipeline(
        VulkanContext& context,
        VkFormat colorFormat,
        VkFormat depthFormat,
        VkDescriptorSetLayout descriptorSetLayout,
        const std::string& uv0VertexShaderPath,
        const std::string& fragmentShaderPath,
        bool enableUV1Variant = false,
        const std::string& uv1VertexShaderPath = {});

    ~VulkanGraphicsPipeline();

    VulkanGraphicsPipeline(const VulkanGraphicsPipeline&) = delete;
    VulkanGraphicsPipeline& operator=(const VulkanGraphicsPipeline&) = delete;

    VkPipeline getHandle() const
    {
        return uv0Pipeline;
    }

    VkPipeline getUV1Handle() const
    {
        return uv1Pipeline;
    }

    VkPipelineLayout getLayout() const
    {
        return pipelineLayout;
    }

    bool hasUV1Variant() const
    {
        return uv1Pipeline != VK_NULL_HANDLE;
    }

private:
    VkShaderModule createShaderModule(const std::string& path);

    VkPipeline createPipeline(
        VkShaderModule vertexShader,
        VkShaderModule fragmentShader,
        VkFormat colorFormat,
        VkFormat depthFormat,
        bool useUV1);

    void createPipelineLayout(VkDescriptorSetLayout descriptorSetLayout);

    VulkanContext& context;

    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;

    VkPipeline uv0Pipeline = VK_NULL_HANDLE;
    VkPipeline uv1Pipeline = VK_NULL_HANDLE;
};