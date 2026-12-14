
#pragma once

#include <cstdint>

struct RendererConfig
{
    // Number of independent offscreen frame resources.
    uint32_t framesInFlight = 2;
    bool vsync = false;
    bool showPresentationFps = true;
};
