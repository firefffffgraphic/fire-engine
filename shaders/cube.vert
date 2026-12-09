
#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inColor;

layout(push_constant) uniform PushConstants
{
    mat4 viewProjection;
    vec4 grid;       // x=gridWidth, y=gridHeight, z=spacing, w=cubeScale
    vec4 animation;  // Unused in this test
} pc;

layout(location = 0) out vec3 fragColor;

void main()
{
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
        pc.viewProjection * vec4(worldPosition, 1.0);

    fragColor = inColor;
}
