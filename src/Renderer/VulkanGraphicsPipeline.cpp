
#include "VulkanGraphicsPipeline.h"
#include "MeshPushConstants.h"

#include <fstream>
#include <vector>
#include <stdexcept>
#include <cstdint>

namespace
{
    std::vector<char> readFile(const std::string& path)
    {
        std::ifstream file(path, std::ios::ate | std::ios::binary);

        if (!file.is_open())
            throw std::runtime_error("Failed to open shader: " + path);

        const size_t size = static_cast<size_t>(file.tellg());

        std::vector<char> data(size);

        file.seekg(0);
        file.read(data.data(), static_cast<std::streamsize>(size));

        if (!file)
            throw std::runtime_error("Failed to read shader: " + path);

        return data;
    }
}

VulkanGraphicsPipeline::VulkanGraphicsPipeline(
    VulkanContext& context,
    VkFormat colorFormat,
    VkFormat depthFormat,
    VkDescriptorSetLayout descriptorSetLayout,
    const std::string& uv0VertexShaderPath,
    const std::string& fragmentShaderPath,
    bool enableUV1Variant,
    const std::string& uv1VertexShaderPath)
    : context(context)
{
    VkShaderModule uv0VertexShader = VK_NULL_HANDLE;
    VkShaderModule uv1VertexShader = VK_NULL_HANDLE;
    VkShaderModule fragmentShader = VK_NULL_HANDLE;

    try
    {
        createPipelineLayout(descriptorSetLayout);

        uv0VertexShader = createShaderModule(uv0VertexShaderPath);
        fragmentShader = createShaderModule(fragmentShaderPath);

        uv0Pipeline = createPipeline(
            uv0VertexShader,
            fragmentShader,
            colorFormat,
            depthFormat,
            false);

        if (enableUV1Variant)
        {
            if (uv1VertexShaderPath.empty())
                throw std::runtime_error(
                    "UV1 pipeline enabled, but no UV1 vertex shader path was provided.");

            uv1VertexShader = createShaderModule(uv1VertexShaderPath);

            uv1Pipeline = createPipeline(
                uv1VertexShader,
                fragmentShader,
                colorFormat,
                depthFormat,
                true);
        }
    }
    catch (...)
    {
        if (uv0Pipeline != VK_NULL_HANDLE)
            vkDestroyPipeline(context.getDevice(), uv0Pipeline, nullptr);

        if (uv1Pipeline != VK_NULL_HANDLE)
            vkDestroyPipeline(context.getDevice(), uv1Pipeline, nullptr);

        if (pipelineLayout != VK_NULL_HANDLE)
            vkDestroyPipelineLayout(context.getDevice(), pipelineLayout, nullptr);

        if (uv0VertexShader != VK_NULL_HANDLE)
            vkDestroyShaderModule(context.getDevice(), uv0VertexShader, nullptr);

        if (uv1VertexShader != VK_NULL_HANDLE)
            vkDestroyShaderModule(context.getDevice(), uv1VertexShader, nullptr);

        if (fragmentShader != VK_NULL_HANDLE)
            vkDestroyShaderModule(context.getDevice(), fragmentShader, nullptr);

        throw;
    }

    if (uv0VertexShader != VK_NULL_HANDLE)
        vkDestroyShaderModule(context.getDevice(), uv0VertexShader, nullptr);

    if (uv1VertexShader != VK_NULL_HANDLE)
        vkDestroyShaderModule(context.getDevice(), uv1VertexShader, nullptr);

    if (fragmentShader != VK_NULL_HANDLE)
        vkDestroyShaderModule(context.getDevice(), fragmentShader, nullptr);
}

VulkanGraphicsPipeline::~VulkanGraphicsPipeline()
{
    if (uv0Pipeline != VK_NULL_HANDLE)
        vkDestroyPipeline(context.getDevice(), uv0Pipeline, nullptr);

    if (uv1Pipeline != VK_NULL_HANDLE)
        vkDestroyPipeline(context.getDevice(), uv1Pipeline, nullptr);

    if (pipelineLayout != VK_NULL_HANDLE)
        vkDestroyPipelineLayout(context.getDevice(), pipelineLayout, nullptr);
}

VkShaderModule VulkanGraphicsPipeline::createShaderModule(
    const std::string& path)
{
    const std::vector<char> code = readFile(path);

    if (code.empty() || code.size() % sizeof(uint32_t) != 0)
        throw std::runtime_error("Invalid SPIR-V shader: " + path);

    VkShaderModuleCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    createInfo.codeSize = code.size();
    createInfo.pCode = reinterpret_cast<const uint32_t*>(code.data());

    VkShaderModule shaderModule = VK_NULL_HANDLE;

    if (vkCreateShaderModule(
        context.getDevice(),
        &createInfo,
        nullptr,
        &shaderModule) != VK_SUCCESS)
    {
        throw std::runtime_error("Failed to create shader module: " + path);
    }

    return shaderModule;
}

void VulkanGraphicsPipeline::createPipelineLayout(
    VkDescriptorSetLayout descriptorSetLayout)
{
    VkPushConstantRange pushConstantRange{};
    pushConstantRange.stageFlags =
        VK_SHADER_STAGE_VERTEX_BIT |
        VK_SHADER_STAGE_FRAGMENT_BIT;
    pushConstantRange.offset = 0;
    pushConstantRange.size = sizeof(MeshPushConstants);

    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &descriptorSetLayout;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &pushConstantRange;

    if (vkCreatePipelineLayout(
        context.getDevice(),
        &layoutInfo,
        nullptr,
        &pipelineLayout) != VK_SUCCESS)
    {
        throw std::runtime_error("Failed to create graphics pipeline layout.");
    }
}

VkPipeline VulkanGraphicsPipeline::createPipeline(
    VkShaderModule vertexShader,
    VkShaderModule fragmentShader,
    VkFormat colorFormat,
    VkFormat depthFormat,
    bool useUV1)
{
    VkPipelineShaderStageCreateInfo shaderStages[2]{};

    shaderStages[0].sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shaderStages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    shaderStages[0].module = vertexShader;
    shaderStages[0].pName = "main";

    shaderStages[1].sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shaderStages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    shaderStages[1].module = fragmentShader;
    shaderStages[1].pName = "main";

    // --------------------------------------------------------
    // Vertex input bindings
    //
    // 0: Position
    // 1: Normal + tangent data
    // 2: UV0
    // 3: UV1
    // --------------------------------------------------------

    VkVertexInputBindingDescription bindings[4]{};

    bindings[0] = { 0, 8, VK_VERTEX_INPUT_RATE_VERTEX };
    bindings[1] = { 1, 12, VK_VERTEX_INPUT_RATE_VERTEX };
    bindings[2] = { 2, 4, VK_VERTEX_INPUT_RATE_VERTEX };
    bindings[3] = { 3, 4, VK_VERTEX_INPUT_RATE_VERTEX };

    // --------------------------------------------------------
    // Vertex attributes
    //
    // Location 2 (tangent) intentionally removed.
    // --------------------------------------------------------

    VkVertexInputAttributeDescription attributes[4]{};

    attributes[0] = {
        0, 0, VK_FORMAT_R16G16B16A16_UNORM, 0
    };

    attributes[1] = {
        1, 1, VK_FORMAT_A2B10G10R10_UNORM_PACK32, 0
    };

    attributes[2] = {
        3, 2, VK_FORMAT_R16G16_SFLOAT, 0
    };

    attributes[3] = {
        4, 3, VK_FORMAT_R16G16_SFLOAT, 0
    };

    VkPipelineVertexInputStateCreateInfo vertexInput{};
    vertexInput.sType =
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

    vertexInput.vertexBindingDescriptionCount = useUV1 ? 4u : 3u;
    vertexInput.pVertexBindingDescriptions = bindings;

    vertexInput.vertexAttributeDescriptionCount = useUV1 ? 4u : 3u;
    vertexInput.pVertexAttributeDescriptions = attributes;

    // --------------------------------------------------------
    // Input assembly
    // --------------------------------------------------------

    VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
    inputAssembly.sType =
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    inputAssembly.primitiveRestartEnable = VK_FALSE;

    // --------------------------------------------------------
    // Viewport
    // --------------------------------------------------------

    VkPipelineViewportStateCreateInfo viewportState{};
    viewportState.sType =
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewportState.viewportCount = 1;
    viewportState.scissorCount = 1;

    // --------------------------------------------------------
    // Rasterization
    // --------------------------------------------------------

    VkPipelineRasterizationStateCreateInfo rasterizer{};
    rasterizer.sType =
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rasterizer.depthClampEnable = VK_FALSE;
    rasterizer.rasterizerDiscardEnable = VK_FALSE;
    rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
    rasterizer.cullMode = VK_CULL_MODE_BACK_BIT;
    rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rasterizer.depthBiasEnable = VK_FALSE;
    rasterizer.lineWidth = 1.0f;

    // --------------------------------------------------------
    // Multisampling
    // --------------------------------------------------------

    VkPipelineMultisampleStateCreateInfo multisampling{};
    multisampling.sType =
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisampling.sampleShadingEnable = VK_FALSE;
    multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    // --------------------------------------------------------
    // Depth
    // --------------------------------------------------------

    VkPipelineDepthStencilStateCreateInfo depthStencil{};
    depthStencil.sType =
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depthStencil.depthTestEnable = VK_TRUE;
    depthStencil.depthWriteEnable = VK_TRUE;
    depthStencil.depthCompareOp = VK_COMPARE_OP_LESS;
    depthStencil.depthBoundsTestEnable = VK_FALSE;
    depthStencil.stencilTestEnable = VK_FALSE;

    // --------------------------------------------------------
    // Color blending
    // --------------------------------------------------------

    VkPipelineColorBlendAttachmentState colorBlendAttachment{};
    colorBlendAttachment.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT |
        VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT |
        VK_COLOR_COMPONENT_A_BIT;
    colorBlendAttachment.blendEnable = VK_FALSE;

    VkPipelineColorBlendStateCreateInfo colorBlending{};
    colorBlending.sType =
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    colorBlending.logicOpEnable = VK_FALSE;
    colorBlending.attachmentCount = 1;
    colorBlending.pAttachments = &colorBlendAttachment;

    // --------------------------------------------------------
    // Dynamic state
    // --------------------------------------------------------

    VkDynamicState dynamicStates[] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR
    };

    VkPipelineDynamicStateCreateInfo dynamicState{};
    dynamicState.sType =
        VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamicState.dynamicStateCount = 2;
    dynamicState.pDynamicStates = dynamicStates;

    // --------------------------------------------------------
    // Dynamic rendering
    // --------------------------------------------------------

    VkPipelineRenderingCreateInfo renderingInfo{};
    renderingInfo.sType =
        VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    renderingInfo.colorAttachmentCount = 1;
    renderingInfo.pColorAttachmentFormats = &colorFormat;
    renderingInfo.depthAttachmentFormat = depthFormat;

    // --------------------------------------------------------
    // Graphics pipeline
    // --------------------------------------------------------

    VkGraphicsPipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType =
        VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipelineInfo.pNext = &renderingInfo;
    pipelineInfo.stageCount = 2;
    pipelineInfo.pStages = shaderStages;
    pipelineInfo.pVertexInputState = &vertexInput;
    pipelineInfo.pInputAssemblyState = &inputAssembly;
    pipelineInfo.pViewportState = &viewportState;
    pipelineInfo.pRasterizationState = &rasterizer;
    pipelineInfo.pMultisampleState = &multisampling;
    pipelineInfo.pDepthStencilState = &depthStencil;
    pipelineInfo.pColorBlendState = &colorBlending;
    pipelineInfo.pDynamicState = &dynamicState;
    pipelineInfo.layout = pipelineLayout;
    pipelineInfo.renderPass = VK_NULL_HANDLE;
    pipelineInfo.subpass = 0;

    VkPipeline pipeline = VK_NULL_HANDLE;

    if (vkCreateGraphicsPipelines(
        context.getDevice(),
        VK_NULL_HANDLE,
        1,
        &pipelineInfo,
        nullptr,
        &pipeline) != VK_SUCCESS)
    {
        throw std::runtime_error("Failed to create graphics pipeline.");
    }

    return pipeline;
}
