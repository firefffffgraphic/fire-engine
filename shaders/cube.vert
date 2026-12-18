#version 460

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inColor;

// Must match FrameConstants in FrameConstants.h.
layout(buffer_reference, std430, buffer_reference_align = 16)
readonly buffer FrameConstantsBuffer
{
    mat4 viewProjection;
    vec4 cameraPosition;
    vec4 frameData;
};

layout(push_constant) uniform PushConstants
{
    layout(offset = 0) uint64_t frameConstantsAddress;
    layout(offset = 8) uint materialIndex;
    layout(offset = 16) vec4 grid;       // x=gridWidth, y=gridHeight, z=spacing, w=cubeScale
    layout(offset = 32) vec4 animation;  // Unused in this test
} pc;

layout(location = 0) out vec3 fragColor;
layout(location = 1) out vec2 fragUV;

void main()
{
    FrameConstantsBuffer frameConstants =
        FrameConstantsBuffer(pc.frameConstantsAddress);

    uint instanceIndex = uint(gl_InstanceIndex);

    uint gridWidth = uint(pc.grid.x);

    uint column = instanceIndex % gridWidth;
    uint row = instanceIndex / gridWidth;

    float x =
        (float(column) - (pc.grid.x - 1.0) * 0.5) *
        pc.grid.z;

    float y =
        ((pc.grid.y - 1.0) * 0.5 - float(row)) *
        pc.grid.z;

    vec3 worldPosition =
        inPosition * pc.grid.w +
        vec3(x, y, 0.0);

    gl_Position =
        frameConstants.viewProjection * vec4(worldPosition, 1.0);

    fragColor = inColor;
    fragUV = inPosition.xy + vec2(0.5);
}
