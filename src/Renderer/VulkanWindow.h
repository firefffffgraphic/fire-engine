
#pragma once

#include <string>

struct GLFWwindow;

class VulkanWindow
{
public:
    VulkanWindow(
        int width,
        int height,
        const std::string& title
    );

    ~VulkanWindow();

    VulkanWindow(const VulkanWindow&) = delete;
    VulkanWindow& operator=(const VulkanWindow&) = delete;

    void pollEvents() const;
    void waitEvents() const;

    void setTitle(const std::string& title) const;

    bool shouldClose() const;

    GLFWwindow* getHandle() const;

    void getFramebufferSize(int& width, int& height) const;

    bool wasResized() const;
    void resetResizedFlag();

private:
    static void framebufferResizeCallback(
        GLFWwindow* window,
        int width,
        int height
    );

private:
    GLFWwindow* window = nullptr;

    bool framebufferResized = false;
};
