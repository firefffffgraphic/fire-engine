#version 450

layout(location = 0) in vec3 fragColor;
layout(location = 1) in vec2 fragUV;
layout(location = 2) in vec3 fragNormal;

layout(location = 0) out vec4 outColor;

void main()
{
    vec3 normal = normalize(fragNormal);

    // Direction from the surface toward the light.
    vec3 lightDir = normalize(vec3(-0.5, 1.0, -0.5));

    float diffuse = max(dot(normal, lightDir), 0.0);

    vec3 ambient = vec3(0.08);
    vec3 lightColor = vec3(1.0);

    vec3 lighting = ambient + lightColor * diffuse;

    outColor = vec4(fragColor * lighting, 1.0);
}