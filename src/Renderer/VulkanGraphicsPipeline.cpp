#include "VulkanGraphicsPipeline.h"
#include "VulkanContext.h"
#include "MeshPushConstants.h"

#include <fstream>
#include <vector>
#include <stdexcept>
#include <cstddef>
#include <cstdint>

VulkanGraphicsPipeline::VulkanGraphicsPipeline(
    VulkanContext& context,
    VkFormat colorFormat,
    VkFormat depthFormat,
    VkDescriptorSetLayout descriptorSetLayout,
    const std::string& vertexShaderPath,
    const std::string& fragmentShaderPath
)
    : context(context)
{
    VkShaderModule vertexShader = VK_NULL_HANDLE;
    VkShaderModule fragmentShader = VK_NULL_HANDLE;

    try
    {
        vertexShader = createShaderModule(vertexShaderPath);
        fragmentShader = createShaderModule(fragmentShaderPath);

        createPipeline(
            vertexShader,
            fragmentShader,
            colorFormat,
            depthFormat,
            descriptorSetLayout
        );
    }
    catch (...)
    {
        if (vertexShader != VK_NULL_HANDLE)
            vkDestroyShaderModule(
                context.getDevice(),
                vertexShader,
                nullptr
            );

        if (fragmentShader != VK_NULL_HANDLE)
            vkDestroyShaderModule(
                context.getDevice(),
                fragmentShader,
                nullptr
            );

        if (pipeline != VK_NULL_HANDLE)
            vkDestroyPipeline(
                context.getDevice(),
                pipeline,
                nullptr
            );

        if (pipelineLayout != VK_NULL_HANDLE)
            vkDestroyPipelineLayout(
                context.getDevice(),
                pipelineLayout,
                nullptr
            );

        throw;
    }

    vkDestroyShaderModule(
        context.getDevice(),
        vertexShader,
        nullptr
    );

    vkDestroyShaderModule(
        context.getDevice(),
        fragmentShader,
        nullptr
    );
}

VulkanGraphicsPipeline::~VulkanGraphicsPipeline()
{
    VkDevice device = context.getDevice();

    if (pipeline != VK_NULL_HANDLE)
        vkDestroyPipeline(device, pipeline, nullptr);

    if (pipelineLayout != VK_NULL_HANDLE)
        vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
}

VkShaderModule VulkanGraphicsPipeline::createShaderModule(
    const std::string& path
)
{
    std::ifstream file(
        path,
        std::ios::ate | std::ios::binary
    );

    if (!file.is_open())
        throw std::runtime_error(
            "Failed to open shader: " + path
        );

    const std::streamsize fileSize = file.tellg();

    if (fileSize <= 0 ||
        fileSize % sizeof(uint32_t) != 0)
    {
        throw std::runtime_error(
            "Invalid SPIR-V shader file: " + path
        );
    }

    std::vector<uint32_t> code(
        static_cast<size_t>(fileSize) / sizeof(uint32_t)
    );

    file.seekg(0);

    file.read(
        reinterpret_cast<char*>(code.data()),
        fileSize
    );

    if (!file)
        throw std::runtime_error(
            "Failed to read shader: " + path
        );

    VkShaderModuleCreateInfo createInfo{};

    createInfo.sType =
        VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;

    createInfo.codeSize =
        static_cast<size_t>(fileSize);

    createInfo.pCode = code.data();

    VkShaderModule shaderModule = VK_NULL_HANDLE;

    const VkResult result = vkCreateShaderModule(
        context.getDevice(),
        &createInfo,
        nullptr,
        &shaderModule
    );

    if (result != VK_SUCCESS)
        throw std::runtime_error(
            "Failed to create shader module: " + path
        );

    return shaderModule;
}

void VulkanGraphicsPipeline::createPipeline(
    VkShaderModule vertexShader,
    VkShaderModule fragmentShader,
    VkFormat colorFormat,
    VkFormat depthFormat,
    VkDescriptorSetLayout descriptorSetLayout
)
{
    VkDevice device = context.getDevice();

    // --------------------------------------------------
    // Pipeline layout
    // --------------------------------------------------

    VkPushConstantRange pushConstantRange{};

    pushConstantRange.stageFlags =
        VK_SHADER_STAGE_VERTEX_BIT |
        VK_SHADER_STAGE_FRAGMENT_BIT;

    pushConstantRange.offset = 0;
    pushConstantRange.size = sizeof(MeshPushConstants);

    VkPipelineLayoutCreateInfo layoutInfo{};

    layoutInfo.sType =
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;

    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &descriptorSetLayout;

    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &pushConstantRange;

    VkResult result = vkCreatePipelineLayout(
        device,
        &layoutInfo,
        nullptr,
        &pipelineLayout
    );

    if (result != VK_SUCCESS)
        throw std::runtime_error(
            "Failed to create graphics pipeline layout!"
        );

    // --------------------------------------------------
    // Shader stages
    // --------------------------------------------------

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

    // --------------------------------------------------
    // Vertex input
    //
    // Binding 0: packed position (8 bytes)
    // Binding 1: packed attributes (12 bytes)
    // --------------------------------------------------

    VkVertexInputBindingDescription bindings[2]{};

    bindings[0].binding = 0;
    bindings[0].stride = 8;
    bindings[0].inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    bindings[1].binding = 1;
    bindings[1].stride = 12;
    bindings[1].inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    VkVertexInputAttributeDescription attributes[4]{};

    // Position: R16G16B16A16_UNORM
    attributes[0].location = 0;
    attributes[0].binding = 0;
    attributes[0].format =
        VK_FORMAT_R16G16B16A16_UNORM;
    attributes[0].offset = 0;

    // Normal: A2B10G10R10_UNORM_PACK32
    attributes[1].location = 1;
    attributes[1].binding = 1;
    attributes[1].format =
        VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    attributes[1].offset = 0;

    // Tangent: A2B10G10R10_UNORM_PACK32
    attributes[2].location = 2;
    attributes[2].binding = 1;
    attributes[2].format =
        VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    attributes[2].offset = 4;

    // UV: R16G16_SFLOAT
    attributes[3].location = 3;
    attributes[3].binding = 1;
    attributes[3].format =
        VK_FORMAT_R16G16_SFLOAT;
    attributes[3].offset = 8;

    VkPipelineVertexInputStateCreateInfo vertexInput{};

    vertexInput.sType =
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

    vertexInput.vertexBindingDescriptionCount = 2;
    vertexInput.pVertexBindingDescriptions = bindings;

    vertexInput.vertexAttributeDescriptionCount = 4;
    vertexInput.pVertexAttributeDescriptions = attributes;

    // --------------------------------------------------
    // Input assembly
    // --------------------------------------------------

    VkPipelineInputAssemblyStateCreateInfo inputAssembly{};

    inputAssembly.sType =
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;

    inputAssembly.topology =
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    inputAssembly.primitiveRestartEnable = VK_FALSE;

    // --------------------------------------------------
    // Viewport and scissor
    // --------------------------------------------------

    VkPipelineViewportStateCreateInfo viewportState{};

    viewportState.sType =
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;

    viewportState.viewportCount = 1;
    viewportState.scissorCount = 1;

    // --------------------------------------------------
    // Rasterization
    // --------------------------------------------------

    VkPipelineRasterizationStateCreateInfo rasterization{};

    rasterization.sType =
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;

    rasterization.depthClampEnable = VK_FALSE;
    rasterization.rasterizerDiscardEnable = VK_FALSE;
    rasterization.cullMode = VK_CULL_MODE_BACK_BIT;
    rasterization.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rasterization.polygonMode = VK_POLYGON_MODE_FILL;
    rasterization.lineWidth = 1.0f;

    // --------------------------------------------------
    // Multisampling
    // --------------------------------------------------

    VkPipelineMultisampleStateCreateInfo multisampling{};

    multisampling.sType =
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;

    multisampling.rasterizationSamples =
        VK_SAMPLE_COUNT_1_BIT;

    // --------------------------------------------------
    // Depth testing
    // --------------------------------------------------

    VkPipelineDepthStencilStateCreateInfo depthStencil{};

    depthStencil.sType =
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;

    depthStencil.depthTestEnable = VK_TRUE;
    depthStencil.depthWriteEnable = VK_TRUE;
    depthStencil.depthCompareOp = VK_COMPARE_OP_LESS;

    depthStencil.depthBoundsTestEnable = VK_FALSE;
    depthStencil.stencilTestEnable = VK_FALSE;

    // --------------------------------------------------
    // Color blending
    // --------------------------------------------------

    VkPipelineColorBlendAttachmentState colorAttachment{};

    colorAttachment.blendEnable = VK_FALSE;

    colorAttachment.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT |
        VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT |
        VK_COLOR_COMPONENT_A_BIT;

    VkPipelineColorBlendStateCreateInfo colorBlending{};

    colorBlending.sType =
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;

    colorBlending.logicOpEnable = VK_FALSE;
    colorBlending.attachmentCount = 1;
    colorBlending.pAttachments = &colorAttachment;

    // --------------------------------------------------
    // Dynamic states
    // --------------------------------------------------

    VkDynamicState dynamicStates[] =
    {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR
    };

    VkPipelineDynamicStateCreateInfo dynamicState{};

    dynamicState.sType =
        VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;

    dynamicState.dynamicStateCount = 2;
    dynamicState.pDynamicStates = dynamicStates;

    // --------------------------------------------------
    // Dynamic rendering compatibility
    // --------------------------------------------------

    VkPipelineRenderingCreateInfo renderingInfo{};

    renderingInfo.sType =
        VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;

    renderingInfo.colorAttachmentCount = 1;
    renderingInfo.pColorAttachmentFormats = &colorFormat;
    renderingInfo.depthAttachmentFormat = depthFormat;

    // --------------------------------------------------
    // Create graphics pipeline
    // --------------------------------------------------

    VkGraphicsPipelineCreateInfo pipelineInfo{};

    pipelineInfo.sType =
        VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;

    pipelineInfo.pNext = &renderingInfo;

    pipelineInfo.stageCount = 2;
    pipelineInfo.pStages = shaderStages;

    pipelineInfo.pVertexInputState = &vertexInput;
    pipelineInfo.pInputAssemblyState = &inputAssembly;
    pipelineInfo.pViewportState = &viewportState;
    pipelineInfo.pRasterizationState = &rasterization;
    pipelineInfo.pMultisampleState = &multisampling;
    pipelineInfo.pDepthStencilState = &depthStencil;
    pipelineInfo.pColorBlendState = &colorBlending;
    pipelineInfo.pDynamicState = &dynamicState;

    pipelineInfo.layout = pipelineLayout;
    pipelineInfo.renderPass = VK_NULL_HANDLE;
    pipelineInfo.subpass = 0;

    result = vkCreateGraphicsPipelines(
        device,
        VK_NULL_HANDLE,
        1,
        &pipelineInfo,
        nullptr,
        &pipeline
    );

    if (result != VK_SUCCESS)
        throw std::runtime_error(
            "Failed to create graphics pipeline!"
        );
}

VkPipeline VulkanGraphicsPipeline::getHandle() const
{
    return pipeline;
}

VkPipelineLayout VulkanGraphicsPipeline::getLayout() const
{
    return pipelineLayout;
}