#version 450

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(buffer_reference, scalar) readonly buffer FrameConstants
{
    mat4 viewProjection;
    vec4 cameraPosition;
    vec4 frameData;
};

layout(push_constant) uniform CubePushConstants
{
    uint64_t frameConstantsAddress;
    uint materialIndex;
    uint padding;

    vec4 grid;
    vec4 animation;
} pushData;

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inColor;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec3 inNormal;

layout(location = 0) out vec3 fragColor;
layout(location = 1) out vec2 fragUV;
layout(location = 2) out vec3 fragNormal;

void main()
{
    FrameConstants frameConstants =
        FrameConstants(pushData.frameConstantsAddress);

    gl_Position =
        frameConstants.viewProjection * vec4(inPosition, 1.0);

    fragColor = inColor;
    fragUV = inUV;
    fragNormal = inNormal;
}