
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

layout(push_constant) uniform MeshPushConstants
{
    uint64_t frameConstantsAddress;
    uint64_t padding;
    mat4 model;
    vec4 positionMin;
    vec4 positionExtent;
    uint materialIndex;
} pushData;

layout(location = 0) in vec4 inPosition;
layout(location = 1) in vec4 inNormal;
layout(location = 2) in vec4 inTangent;
layout(location = 3) in vec2 inUV;

layout(location = 0) out vec3 fragWorldPosition;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec3 fragTangent;
layout(location = 3) out vec2 fragUV;

void main()
{
    FrameConstants frame =
        FrameConstants(pushData.frameConstantsAddress);

    // Reconstruct the original position from UNORM16.
    vec3 localPosition =
        pushData.positionMin.xyz +
        inPosition.xyz * pushData.positionExtent.xyz;

    vec4 worldPosition =
        pushData.model * vec4(localPosition, 1.0);

    // The packed 10-bit components are UNORM values.
    vec3 localNormal = normalize(inNormal.xyz * 2.0 - 1.0);
    vec3 localTangent = normalize(inTangent.xyz * 2.0 - 1.0);

    mat3 normalMatrix = transpose(inverse(mat3(pushData.model)));

    fragWorldPosition = worldPosition.xyz;
    fragNormal = normalize(normalMatrix * localNormal);
    fragTangent = normalize(normalMatrix * localTangent);
    fragUV = inUV;

    gl_Position = frame.viewProjection * worldPosition;
}
