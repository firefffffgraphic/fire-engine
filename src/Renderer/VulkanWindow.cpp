
#include "VulkanWindow.h"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <stdexcept>
#include <iostream>

VulkanWindow::VulkanWindow(
    int width,
    int height,
    const std::string& title
)
{
    if (!glfwInit())
    {
        throw std::runtime_error("Failed to initialize GLFW!");
    }

    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);

    window = glfwCreateWindow(
        width,
        height,
        title.c_str(),
        nullptr,
        nullptr
    );

    if (!window)
    {
        glfwTerminate();
        throw std::runtime_error("Failed to create GLFW window!");
    }

    glfwSetWindowUserPointer(window, this);

    glfwSetFramebufferSizeCallback(
        window,
        framebufferResizeCallback
    );

    std::cout << "GLFW window created successfully!\n";
}

VulkanWindow::~VulkanWindow()
{
    if (window)
    {
        glfwDestroyWindow(window);
        window = nullptr;
    }

    glfwTerminate();
}

void VulkanWindow::pollEvents() const
{
    glfwPollEvents();
}

void VulkanWindow::waitEvents() const
{
    glfwWaitEvents();
}

bool VulkanWindow::shouldClose() const
{
    return glfwWindowShouldClose(window);
}

GLFWwindow* VulkanWindow::getHandle() const
{
    return window;
}

void VulkanWindow::getFramebufferSize(
    int& width,
    int& height
) const
{
    glfwGetFramebufferSize(window, &width, &height);
}

bool VulkanWindow::wasResized() const
{
    return framebufferResized;
}

void VulkanWindow::resetResizedFlag()
{
    framebufferResized = false;
}

void VulkanWindow::framebufferResizeCallback(
    GLFWwindow* window,
    int width,
    int height
)
{
    auto* vulkanWindow = static_cast<VulkanWindow*>(
        glfwGetWindowUserPointer(window)
        );

    if (vulkanWindow)
    {
        vulkanWindow->framebufferResized = true;
    }
}

void VulkanWindow::setTitle(const std::string& title) const
{
    glfwSetWindowTitle(window, title.c_str());
}