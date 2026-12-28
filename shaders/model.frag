
#version 450

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_nonuniform_qualifier : require

layout(location = 0) in vec3 fragWorldPosition;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragUV0;
layout(location = 3) in vec2 fragUV1;

layout(location = 0) out vec4 outColor;

// ------------------------------------------------------------
// IBL settings
// ------------------------------------------------------------

const float DIFFUSE_IBL_INTENSITY  = 0.7;
const float SPECULAR_IBL_INTENSITY = 0.7;

const float MAX_REFLECTION_LOD = 8.0;

// ------------------------------------------------------------
// Push constants
// ------------------------------------------------------------

layout(push_constant) uniform MeshPushConstants
{
    uint64_t frameConstantsAddress;
    uint64_t padding;
    mat4 model;
    vec4 positionMin;
    vec4 positionExtent;
    uint materialIndex;
} pushData;

// ------------------------------------------------------------
// Frame constants
// ------------------------------------------------------------

layout(buffer_reference, scalar, buffer_reference_align = 16)
readonly buffer FrameConstants
{
    mat4 viewProjection;
    vec4 cameraPosition;
    vec4 frameData;
};

// ------------------------------------------------------------
// Textures
// ------------------------------------------------------------

layout(set = 0, binding = 0) uniform sampler2D textures[];

layout(set = 0, binding = 2) uniform samplerCube irradianceMap;
layout(set = 0, binding = 3) uniform samplerCube prefilteredMap;
layout(set = 0, binding = 4) uniform sampler2D brdfLUT;

// ------------------------------------------------------------
// GPU material
// ------------------------------------------------------------

struct GPUMaterial
{
    vec4 baseColorFactor;
    vec4 emissiveFactor;

    uint packedFactors[2];

    uint baseColorTexture;
    uint normalTexture;
    uint metallicRoughnessTexture;
    uint occlusionTexture;
    uint emissiveTexture;

    uint uvSets;
};

layout(std430, set = 0, binding = 1) readonly buffer MaterialBuffer
{
    GPUMaterial materials[];
};

const uint INVALID_TEXTURE = 0xFFFFFFFFu;

// ------------------------------------------------------------
// UV selection
// ------------------------------------------------------------

vec2 getUV(uint uvSet)
{
    return uvSet == 1u ? fragUV1 : fragUV0;
}

// ------------------------------------------------------------
// Normal mapping: derivative-based TBN
// ------------------------------------------------------------

vec3 calculateNormal(
    vec3 worldPosition,
    vec2 uv,
    vec3 N,
    vec3 tangentNormal)
{
    N = normalize(N);

    vec3 dpdx = dFdx(worldPosition);
    vec3 dpdy = dFdy(worldPosition);

    vec2 duvdx = dFdx(uv);
    vec2 duvdy = dFdy(uv);

    float determinant =
        duvdx.x * duvdy.y -
        duvdx.y * duvdy.x;

    float derivativeScale =
        length(duvdx) * length(duvdy);

    if (derivativeScale < 1e-20 ||
        abs(determinant) < derivativeScale * 1e-6)
    {
        return N;
    }

    float invDeterminant = 1.0 / determinant;

    vec3 T = (
        dpdx * duvdy.y -
        dpdy * duvdx.y
    ) * invDeterminant;

    vec3 B = (
        dpdy * duvdx.x -
        dpdx * duvdy.x
    ) * invDeterminant;

    float originalTangentLengthSquared = dot(T, T);

    T -= N * dot(N, T);

    float tangentLengthSquared = dot(T, T);

    if (originalTangentLengthSquared < 1e-20 ||
        tangentLengthSquared < originalTangentLengthSquared * 1e-8)
    {
        return N;
    }

    T *= inversesqrt(tangentLengthSquared);

    float handedness =
        dot(cross(N, T), B) < 0.0 ? -1.0 : 1.0;

    B = normalize(cross(N, T)) * handedness;

    return normalize(
        T * tangentNormal.x +
        B * tangentNormal.y +
        N * tangentNormal.z
    );
}

// ------------------------------------------------------------
// Fresnel
// ------------------------------------------------------------

vec3 fresnelSchlickRoughness(
    float cosTheta,
    vec3 F0,
    float roughness)
{
    return F0 +
        (max(vec3(1.0 - roughness), F0) - F0) *
        pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

// ------------------------------------------------------------
// Main
// ------------------------------------------------------------

void main()
{
    GPUMaterial material =
        materials[pushData.materialIndex];

    FrameConstants frame =
        FrameConstants(pushData.frameConstantsAddress);

    vec3 V = normalize(
        frame.cameraPosition.xyz - fragWorldPosition
    );

    // --------------------------------------------------------
    // Material factors
    // --------------------------------------------------------

    vec2 metallicRoughnessFactors =
        unpackHalf2x16(material.packedFactors[0]);

    vec2 normalOcclusionFactors =
        unpackHalf2x16(material.packedFactors[1]);

    float metallic = metallicRoughnessFactors.x;
    float roughness = metallicRoughnessFactors.y;

    float normalScale = normalOcclusionFactors.x;
    float occlusionStrength = normalOcclusionFactors.y;

    // --------------------------------------------------------
    // Base color
    // --------------------------------------------------------

    vec4 baseColor = material.baseColorFactor;

    if (material.baseColorTexture != INVALID_TEXTURE)
    {
        vec2 uv = getUV(material.uvSets & 1u);

        baseColor *= texture(
            textures[nonuniformEXT(material.baseColorTexture)],
            uv
        );
    }

    // --------------------------------------------------------
    // Metallic / roughness
    // --------------------------------------------------------

    if (material.metallicRoughnessTexture != INVALID_TEXTURE)
    {
        vec2 uv = getUV((material.uvSets >> 2u) & 1u);

        vec4 mr = texture(
            textures[nonuniformEXT(material.metallicRoughnessTexture)],
            uv
        );

        roughness *= mr.g;
        metallic *= mr.b;
    }

    metallic = clamp(metallic, 0.0, 1.0);
    roughness = clamp(roughness, 0.04, 1.0);

    // --------------------------------------------------------
    // Normal mapping
    // --------------------------------------------------------

    vec3 N = normalize(fragNormal);

    if (material.normalTexture != INVALID_TEXTURE)
    {
        vec2 uv = getUV((material.uvSets >> 1u) & 1u);

        vec2 normalXY = textureGrad(
            textures[nonuniformEXT(material.normalTexture)],
            uv,
            dFdx(uv),
            dFdy(uv)
        ).rg;

        normalXY = normalXY * 2.0 - 1.0;
        normalXY *= normalScale;

        float normalZ = sqrt(max(
            0.0,
            1.0 - dot(normalXY, normalXY)
        ));

        vec3 tangentNormal = normalize(
            vec3(normalXY, normalZ)
        );

        N = calculateNormal(
            fragWorldPosition,
            uv,
            N,
            tangentNormal
        );
    }

    // --------------------------------------------------------
    // Ambient occlusion
    // --------------------------------------------------------

    float ao = 1.0;

    if (material.occlusionTexture != INVALID_TEXTURE)
    {
        vec2 uv = getUV((material.uvSets >> 3u) & 1u);

        float sampledAO = texture(
            textures[nonuniformEXT(material.occlusionTexture)],
            uv
        ).r;

        ao = mix(1.0, sampledAO, occlusionStrength);
    }

    // --------------------------------------------------------
    // Image-based lighting
    // --------------------------------------------------------

    float NdotV = max(dot(N, V), 0.0);

    vec3 F0 = mix(
        vec3(0.04),
        baseColor.rgb,
        metallic
    );

    vec3 F = fresnelSchlickRoughness(
        NdotV,
        F0,
        roughness
    );

    vec3 kS = F;
    vec3 kD = (vec3(1.0) - kS) * (1.0 - metallic);

    // Diffuse irradiance

    vec3 irradiance = texture(
        irradianceMap,
        N
    ).rgb;

    vec3 diffuseIBL =
        irradiance *
        baseColor.rgb *
        DIFFUSE_IBL_INTENSITY;

    // Specular reflection

    vec3 R = reflect(-V, N);

    vec3 prefilteredColor = textureLod(
        prefilteredMap,
        R,
        roughness * MAX_REFLECTION_LOD
    ).rgb;

    // BRDF integration

    vec2 brdfUV = clamp(
        vec2(NdotV, roughness),
        vec2(0.001),
        vec2(0.999)
    );

    vec2 brdf = texture(brdfLUT, brdfUV).rg;

    vec3 specularIBL =
        prefilteredColor *
        (F * brdf.x + brdf.y) *
        SPECULAR_IBL_INTENSITY;

    // Final ambient lighting

    vec3 color =
        kD * diffuseIBL * ao +
        specularIBL;

    // --------------------------------------------------------
    // Emissive
    // --------------------------------------------------------

    vec3 emissive = material.emissiveFactor.rgb;

    if (material.emissiveTexture != INVALID_TEXTURE)
    {
        vec2 uv = getUV((material.uvSets >> 4u) & 1u);

        emissive *= texture(
            textures[nonuniformEXT(material.emissiveTexture)],
            uv
        ).rgb;
    }

    color += emissive;

    // --------------------------------------------------------
    // Output
    // --------------------------------------------------------

    outColor = vec4(color, baseColor.a);
}
