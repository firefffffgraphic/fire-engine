
#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct ImageData
{
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> pixels;

    bool isValid() const
    {
        return width > 0 &&
            height > 0 &&
            pixels.size() ==
            static_cast<size_t>(width) * height * 4;
    }
};

class ImageLoader
{
public:
    // Loads an image and converts it to tightly packed RGBA8.
    // Images are not vertically flipped.
    static ImageData loadRGBA8(const std::string& filepath);
};
