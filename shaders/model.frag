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
// Bindless textures
// ------------------------------------------------------------

layout(set = 0, binding = 0) uniform sampler2D textures[];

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

const float PI = 3.14159265359;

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
// GGX normal distribution
// ------------------------------------------------------------

float distributionGGX(float NdotH, float roughness)
{
    float alpha = roughness * roughness;
    float alpha2 = alpha * alpha;

    float NdotH2 = NdotH * NdotH;

    float denominator =
        NdotH2 * (alpha2 - 1.0) + 1.0;

    return alpha2 /
        max(PI * denominator * denominator, 1e-7);
}

// ------------------------------------------------------------
// Smith-Schlick geometry
// ------------------------------------------------------------

float geometrySchlickGGX(float NdotV, float roughness)
{
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;

    return NdotV /
        max(NdotV * (1.0 - k) + k, 1e-7);
}

float geometrySmith(
    float NdotV,
    float NdotL,
    float roughness)
{
    float geometryV =
        geometrySchlickGGX(NdotV, roughness);

    float geometryL =
        geometrySchlickGGX(NdotL, roughness);

    return geometryV * geometryL;
}

// ------------------------------------------------------------
// Schlick Fresnel
// ------------------------------------------------------------

vec3 fresnelSchlick(float cosTheta, vec3 F0)
{
    return F0 +
        (1.0 - F0) *
        pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

// ------------------------------------------------------------
// Main
// ------------------------------------------------------------

void main()
{
    GPUMaterial material =
        materials[pushData.materialIndex];

    // --------------------------------------------------------
    // Frame constants and camera
    // --------------------------------------------------------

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
    // Metallic / roughness texture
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
    // Directional light
    // --------------------------------------------------------

    vec3 lightDirection =
        normalize(vec3(0.4, 0.8, 0.3));

    vec3 lightColor = vec3(10);

    vec3 L = lightDirection;
    vec3 H = normalize(V + L);

    float NdotV = max(dot(N, V), 0.0);
    float NdotL = max(dot(N, L), 0.0);
    float NdotH = max(dot(N, H), 0.0);
    float HdotV = max(dot(H, V), 0.0);

    // --------------------------------------------------------
    // Cook-Torrance BRDF
    // --------------------------------------------------------

    vec3 F0 = mix(
        vec3(0.04),
        baseColor.rgb,
        metallic
    );

    vec3 F = fresnelSchlick(HdotV, F0);

    float D = distributionGGX(NdotH, roughness);

    float G = geometrySmith(
        NdotV,
        NdotL,
        roughness
    );

    vec3 numerator = D * G * F;

    float denominator =
        max(4.0 * NdotV * NdotL, 1e-5);

    vec3 specular = numerator / denominator;

    vec3 kS = F;
    vec3 kD = (vec3(1.0) - kS) * (1.0 - metallic);

    vec3 diffuse =
        kD * baseColor.rgb / PI;

    vec3 directLighting = vec3(0.0);

    if (NdotL > 0.0 && NdotV > 0.0)
    {
        directLighting =
            (diffuse + specular) *
            lightColor *
            NdotL;
    }

    // --------------------------------------------------------
    // Ambient approximation
    // --------------------------------------------------------

    vec3 ambient =
        baseColor.rgb *
        (1.0 - metallic) *
        0.15 *
        ao;

    vec3 color = ambient + directLighting;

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