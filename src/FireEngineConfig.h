#pragma once

#include "Renderer/RendererConfig.h"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>

struct FireEngineWindowConfig
{
    uint32_t width = 1280;
    uint32_t height = 720;
    std::string title = "FireEngine";
};

struct FireEngineConfig
{
    FireEngineWindowConfig window{};
    RendererConfig renderer{};

    // Capacities of each frame's dynamic geometry arenas.
    VkDeviceSize dynamicVertexBufferSize = 64 * 1024;
    VkDeviceSize dynamicIndexBufferSize = 64 * 1024;

    // Number of independent upload command-buffer slots.
    uint32_t uploadFramesInFlight = 3;
};
