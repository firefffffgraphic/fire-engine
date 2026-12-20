#version 450

#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_nonuniform_qualifier : require

layout(location = 0) in vec3 fragWorldPosition;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec3 fragTangent;
layout(location = 3) in vec2 fragUV;

layout(location = 0) out vec4 outColor;

// Binding 0: bindless textures.
layout(set = 0, binding = 0) uniform sampler2D textures[];

// GPU material layout must match GPUMaterial.h.
struct GPUMaterial
{
    vec4 baseColorFactor;
    vec4 emissiveFactor;

    float metallicFactor;
    float roughnessFactor;
    float normalScale;
    float occlusionStrength;

    uint baseColorTexture;
    uint normalTexture;
    uint metallicRoughnessTexture;
    uint occlusionTexture;
    uint emissiveTexture;

    uint padding0;
    uint padding1;
    uint padding2;
};

// Binding 1: material storage buffer.
layout(std430, set = 0, binding = 1) readonly buffer MaterialBuffer
{
    GPUMaterial materials[];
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

const uint INVALID_TEXTURE = 0xFFFFFFFFu;

void main()
{
    GPUMaterial material = materials[pushData.materialIndex];

    vec4 baseColor = material.baseColorFactor;

    // Sample base-color texture when one is assigned.
    if (material.baseColorTexture != INVALID_TEXTURE)
    {
        vec4 textureColor = texture(
            textures[nonuniformEXT(material.baseColorTexture)],
            fragUV
        );

        baseColor *= textureColor;
    }

    outColor = baseColor;
}