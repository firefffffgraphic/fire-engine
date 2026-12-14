
#include "InspectorCameraController.h"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <glm/geometric.hpp>
#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <cmath>

InspectorCameraController*
InspectorCameraController::activeController = nullptr;

InspectorCameraController::InspectorCameraController(
    Camera& camera,
    GLFWwindow* window,
    const glm::vec3& target)
    : camera(camera),
    window(window),
    orbitTarget(target)
{
    if (!window)
        return;

    distance = glm::length(
        camera.getPosition() - orbitTarget
    );

    distance = std::max(distance, 0.1f);

    camera.setTarget(orbitTarget);
    updateCameraPosition();

    activeController = this;

    previousScrollCallback =
        glfwSetScrollCallback(window, scrollCallback);
}

InspectorCameraController::~InspectorCameraController()
{
    if (window)
    {
        glfwSetScrollCallback(window, previousScrollCallback);
    }

    if (activeController == this)
    {
        activeController = nullptr;
    }
}

void InspectorCameraController::update(float deltaTime)
{
    if (!window || !enabled)
        return;

    processMouse();
    processZoom();
}

void InspectorCameraController::setEnabled(bool newEnabled)
{
    if (enabled == newEnabled)
        return;

    enabled = newEnabled;

    firstMouse = true;

    leftMouseWasPressed = false;
    middleMouseWasPressed = false;
    rightMouseWasPressed = false;

    scrollDelta = 0.0;
}

void InspectorCameraController::setOrbitSpeed(float speed)
{
    orbitSpeed = std::max(0.0f, speed);
}

void InspectorCameraController::setPanSpeed(float speed)
{
    panSpeed = std::max(0.0f, speed);
}

void InspectorCameraController::setDollySpeed(float speed)
{
    dollySpeed = std::max(0.0f, speed);
}

void InspectorCameraController::setZoomSpeed(float speed)
{
    zoomSpeed = std::max(0.0f, speed);
}

// --------------------------------------------------
// Scroll Callback
// --------------------------------------------------

void InspectorCameraController::scrollCallback(
    GLFWwindow* window,
    double xOffset,
    double yOffset)
{
    InspectorCameraController* controller = activeController;

    if (!controller || controller->window != window)
        return;

    if (controller->enabled)
    {
        controller->scrollDelta += yOffset;
    }

    if (controller->previousScrollCallback)
    {
        controller->previousScrollCallback(
            window,
            xOffset,
            yOffset
        );
    }
}

// --------------------------------------------------
// Mouse Input
// --------------------------------------------------

void InspectorCameraController::processMouse()
{
    const bool altPressed =
        glfwGetKey(window, GLFW_KEY_LEFT_ALT) == GLFW_PRESS ||
        glfwGetKey(window, GLFW_KEY_RIGHT_ALT) == GLFW_PRESS;

    const bool leftPressed =
        glfwGetMouseButton(
            window,
            GLFW_MOUSE_BUTTON_LEFT
        ) == GLFW_PRESS;

    const bool middlePressed =
        glfwGetMouseButton(
            window,
            GLFW_MOUSE_BUTTON_MIDDLE
        ) == GLFW_PRESS;

    const bool rightPressed =
        glfwGetMouseButton(
            window,
            GLFW_MOUSE_BUTTON_RIGHT
        ) == GLFW_PRESS;

    double mouseX = 0.0;
    double mouseY = 0.0;

    glfwGetCursorPos(window, &mouseX, &mouseY);

    if (firstMouse)
    {
        lastMouseX = mouseX;
        lastMouseY = mouseY;
        firstMouse = false;
    }

    const float deltaX =
        static_cast<float>(mouseX - lastMouseX);

    const float deltaY =
        static_cast<float>(mouseY - lastMouseY);

    lastMouseX = mouseX;
    lastMouseY = mouseY;

    if (altPressed)
    {
        if (leftPressed)
            orbit(deltaX, deltaY);

        else if (middlePressed)
            pan(deltaX, deltaY);

        else if (rightPressed)
            dolly(deltaY);
    }

    leftMouseWasPressed = leftPressed;
    middleMouseWasPressed = middlePressed;
    rightMouseWasPressed = rightPressed;
}

// --------------------------------------------------
// Orbit
// --------------------------------------------------

void InspectorCameraController::orbit(
    float deltaX,
    float deltaY)
{
    const float yaw =
        deltaX * orbitSpeed;

    const float pitch =
        -deltaY * orbitSpeed;

    camera.rotate(yaw, pitch);

    updateCameraPosition();
}

// --------------------------------------------------
// Pan
// --------------------------------------------------

void InspectorCameraController::pan(
    float deltaX,
    float deltaY)
{
    const glm::vec3 panOffset =
        camera.getRight() *
        (-deltaX * panSpeed * distance)
        +
        camera.getUp() *
        (deltaY * panSpeed * distance);

    orbitTarget += panOffset;

    camera.move(panOffset);
}

// --------------------------------------------------
// Dolly
// --------------------------------------------------

void InspectorCameraController::dolly(float deltaY)
{
    distance *= std::exp(
        deltaY * dollySpeed
    );

    distance = std::clamp(
        distance,
        0.1f,
        1000.0f
    );

    updateCameraPosition();
}

// --------------------------------------------------
// Scroll Zoom
// --------------------------------------------------

void InspectorCameraController::processZoom()
{
    if (scrollDelta == 0.0)
        return;

    distance *= std::exp(
        static_cast<float>(-scrollDelta) * zoomSpeed
    );

    distance = std::clamp(
        distance,
        0.1f,
        1000.0f
    );

    updateCameraPosition();

    scrollDelta = 0.0;
}

// --------------------------------------------------
// Camera Position
// --------------------------------------------------

void InspectorCameraController::updateCameraPosition()
{
    const glm::vec3 newPosition =
        orbitTarget - camera.getForward() * distance;

    camera.setPosition(newPosition);
}
