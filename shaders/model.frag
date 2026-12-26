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
// Frame constants
// ------------------------------------------------------------

layout(buffer_reference, scalar) readonly buffer FrameConstants
{
    mat4 viewProjection;
    vec4 cameraPosition;
    vec4 frameData;
};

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
// Bindless textures
// ------------------------------------------------------------

layout(set = 0, binding = 0) uniform sampler2D textures[];

// ------------------------------------------------------------
// GPU material: 64 bytes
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
// Derivative-based normal mapping
// ------------------------------------------------------------

vec3 calculateNormal(
    vec3 worldPosition,
    vec2 uv,
    vec3 N,
    vec3 tangentNormal)
{
    vec3 dp1 = dFdx(worldPosition);
    vec3 dp2 = dFdy(worldPosition);

    vec2 duv1 = dFdx(uv);
    vec2 duv2 = dFdy(uv);

    float determinant =
        duv1.x * duv2.y -
        duv1.y * duv2.x;

    // Degenerate UV mapping: retain the geometric normal.
    if (abs(determinant) < 1e-10)
        return N;

    // Reconstruct tangent and bitangent from the selected UV set.
    vec3 T =
        (dp1 * duv2.y - dp2 * duv1.y) / determinant;

    vec3 B =
        (dp2 * duv1.x - dp1 * duv2.x) / determinant;

    // Orthogonalize the tangent basis against the geometric normal.
    T -= N * dot(N, T);

    float tangentLength2 = dot(T, T);
    float bitangentLength2 = dot(B, B);

    if (tangentLength2 < 1e-12 ||
        bitangentLength2 < 1e-12)
    {
        return N;
    }

    T *= inversesqrt(tangentLength2);

    B -= N * dot(N, B);
    B -= T * dot(T, B);

    bitangentLength2 = dot(B, B);

    if (bitangentLength2 < 1e-12)
        return N;

    B *= inversesqrt(bitangentLength2);

    return normalize(
        T * tangentNormal.x +
        B * tangentNormal.y +
        N * tangentNormal.z
    );
}

// ------------------------------------------------------------
// PBR functions
// ------------------------------------------------------------

float distributionGGX(
    vec3 N,
    vec3 H,
    float roughness)
{
    float a = roughness * roughness;
    float a2 = a * a;

    float NdotH = max(dot(N, H), 0.0);
    float NdotH2 = NdotH * NdotH;

    float denominator =
        NdotH2 * (a2 - 1.0) + 1.0;

    return a2 /
        max(PI * denominator * denominator, 0.000001);
}

float geometrySchlickGGX(
    float NdotV,
    float roughness)
{
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;

    return NdotV /
        max(NdotV * (1.0 - k) + k, 0.000001);
}

float geometrySmith(
    vec3 N,
    vec3 V,
    vec3 L,
    float roughness)
{
    float NdotV = max(dot(N, V), 0.0);
    float NdotL = max(dot(N, L), 0.0);

    float ggxV = geometrySchlickGGX(NdotV, roughness);
    float ggxL = geometrySchlickGGX(NdotL, roughness);

    return ggxV * ggxL;
}

vec3 fresnelSchlick(
    float cosTheta,
    vec3 F0)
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

    FrameConstants frame =
        FrameConstants(pushData.frameConstantsAddress);

    // Unpack FP16 material factors.
    vec2 metallicRoughness =
        unpackHalf2x16(material.packedFactors[0]);

    vec2 normalOcclusion =
        unpackHalf2x16(material.packedFactors[1]);

    float metallic = metallicRoughness.x;
    float roughness = metallicRoughness.y;
    float normalScale = normalOcclusion.x;
    float occlusionStrength = normalOcclusion.y;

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
    roughness = clamp(roughness, 0.045, 1.0);

    // --------------------------------------------------------
    // Surface normal
    // --------------------------------------------------------

    vec3 N = normalize(fragNormal);

    if (material.normalTexture != INVALID_TEXTURE)
    {
        vec2 uv = getUV((material.uvSets >> 1u) & 1u);

        vec3 tangentNormal = texture(
            textures[nonuniformEXT(material.normalTexture)],
            uv
        ).xyz;

        tangentNormal = tangentNormal * 2.0 - 1.0;
        tangentNormal.xy *= normalScale;
        tangentNormal = normalize(tangentNormal);

        N = calculateNormal(
            fragWorldPosition,
            uv,
            N,
            tangentNormal
        );
    }

    // --------------------------------------------------------
    // View and directional light
    // --------------------------------------------------------

    vec3 V = normalize(
        frame.cameraPosition.xyz - fragWorldPosition
    );

    vec3 lightDirection = normalize(
        vec3(-0.4, -1.0, -0.3)
    );

    vec3 L = -lightDirection;
    vec3 H = normalize(V + L);

    vec3 lightColor = vec3(1.0);
    float lightIntensity = 35.0;

    float NdotL = max(dot(N, L), 0.0);
    float NdotV = max(dot(N, V), 0.0);

    // --------------------------------------------------------
    // Cook-Torrance BRDF
    // --------------------------------------------------------

    vec3 albedo = baseColor.rgb;

    vec3 F0 = mix(
        vec3(0.04),
        albedo,
        metallic
    );

    vec3 F = fresnelSchlick(
        max(dot(H, V), 0.0),
        F0
    );

    float D = distributionGGX(N, H, roughness);

    float G = geometrySmith(
        N,
        V,
        L,
        roughness
    );

    vec3 numerator = D * G * F;

    float denominator =
        4.0 * NdotV * NdotL + 0.0001;

    vec3 specular = numerator / denominator;

    vec3 kS = F;
    vec3 kD = (vec3(1.0) - kS) * (1.0 - metallic);

    vec3 directLighting =
        (kD * albedo / PI + specular) *
        lightColor *
        lightIntensity *
        NdotL;

    // --------------------------------------------------------
    // Ambient approximation and occlusion
    // --------------------------------------------------------

    float ao = 1.0;

    if (material.occlusionTexture != INVALID_TEXTURE)
    {
        vec2 uv = getUV((material.uvSets >> 3u) & 1u);

        float sampledAO = texture(
            textures[nonuniformEXT(material.occlusionTexture)],
            uv
        ).r;

        ao = mix(
            1.0,
            sampledAO,
            occlusionStrength
        );
    }

    vec3 ambient = vec3(0.03) * albedo;
    ambient *= ao;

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

    // --------------------------------------------------------
    // Final color
    // --------------------------------------------------------

    vec3 color =
        directLighting +
        ambient +
        emissive;

    outColor = vec4(color, baseColor.a);
}