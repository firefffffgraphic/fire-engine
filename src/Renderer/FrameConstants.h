#pragma once

#include <glm/glm.hpp>

#include <cstddef>

// Data shared with shaders through a buffer device address.
// Keep this layout compatible with the GLSL buffer-reference declaration.
struct alignas(16) FrameConstants
{
    glm::mat4 viewProjection{ 1.0f };

    // xyz = camera world position, w = 1.
    glm::vec4 cameraPosition{ 0.0f, 0.0f, 0.0f, 1.0f };

    // x = elapsed time in seconds
    // y = frame delta time in seconds
    // z,w = reserved
    glm::vec4 frameData{ 0.0f };
};

static_assert(offsetof(FrameConstants, viewProjection) == 0);
static_assert(offsetof(FrameConstants, cameraPosition) == 64);
static_assert(offsetof(FrameConstants, frameData) == 80);
static_assert(sizeof(FrameConstants) == 96);
