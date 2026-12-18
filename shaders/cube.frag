#version 460

#extension GL_EXT_nonuniform_qualifier : require

layout(location = 0) in vec3 fragColor;
layout(location = 1) in vec2 fragUV;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D textures[];

layout(push_constant) uniform PushConstants
{
    layout(offset = 8) uint materialIndex;
} pc;

void main()
{
    // UINT32_MAX is a deliberate no-texture sentinel used by the current
    // sample scene. Valid material indices use the global bindless array.
    vec4 albedo = vec4(1.0);

    if (pc.materialIndex != 0xffffffffu)
        albedo = texture(textures[nonuniformEXT(pc.materialIndex)], fragUV);

    outColor = vec4(fragColor, 1.0) * albedo;
}
