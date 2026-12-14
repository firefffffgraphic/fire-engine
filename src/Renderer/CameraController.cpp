
#include "CameraController.h"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <algorithm>

CameraController::CameraController(
    Camera& camera,
    GLFWwindow* window)
    : camera(camera),
    window(window)
{
    if (window)
        setMouseCaptured(true);
}

CameraController::~CameraController()
{
    if (window)
        setMouseCaptured(false);
}

void CameraController::update(float deltaTime)
{
    if (!window)
        return;

    deltaTime = std::clamp(deltaTime, 0.0f, 0.1f);

    const bool escapePressed =
        glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS;

    if (escapePressed && !escapeWasPressed)
    {
        setMouseCaptured(!mouseCaptured);
    }

    escapeWasPressed = escapePressed;

    const bool leftMousePressed =
        glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;

    if (leftMousePressed && !leftMouseWasPressed && !mouseCaptured)
    {
        setMouseCaptured(true);
    }

    leftMouseWasPressed = leftMousePressed;

    processKeyboard(deltaTime);

    if (mouseCaptured)
        processMouse();
}

void CameraController::processKeyboard(float deltaTime)
{
    float speed = movementSpeed;

    if (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS)
        speed *= fastMovementMultiplier;

    const float velocity = speed * deltaTime;

    glm::vec3 movement(0.0f);

    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS)
        movement += camera.getForward();

    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS)
        movement -= camera.getForward();

    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS)
        movement += camera.getRight();

    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS)
        movement -= camera.getRight();

    if (glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS)
        movement += camera.getUp();

    if (glfwGetKey(window, GLFW_KEY_LEFT_CONTROL) == GLFW_PRESS)
        movement -= camera.getUp();

    if (glm::length(movement) > 0.0f)
    {
        movement = glm::normalize(movement);
        camera.move(movement * velocity);
    }
}

void CameraController::processMouse()
{
    double mouseX = 0.0;
    double mouseY = 0.0;

    glfwGetCursorPos(window, &mouseX, &mouseY);

    if (firstMouse)
    {
        lastMouseX = mouseX;
        lastMouseY = mouseY;
        firstMouse = false;
        return;
    }

    const float deltaX =
        static_cast<float>(mouseX - lastMouseX);

    const float deltaY =
        static_cast<float>(lastMouseY - mouseY);

    lastMouseX = mouseX;
    lastMouseY = mouseY;

    camera.rotate(
        deltaX * mouseSensitivity,
        deltaY * mouseSensitivity
    );
}

void CameraController::setMovementSpeed(float speed)
{
    movementSpeed = std::max(0.0f, speed);
}

void CameraController::setFastMovementMultiplier(float multiplier)
{
    fastMovementMultiplier = std::max(1.0f, multiplier);
}

void CameraController::setMouseSensitivity(float sensitivity)
{
    mouseSensitivity = std::max(0.0f, sensitivity);
}

void CameraController::setMouseCaptured(bool captured)
{
    if (!window || mouseCaptured == captured)
        return;

    mouseCaptured = captured;
    firstMouse = true;

    glfwSetInputMode(
        window,
        GLFW_CURSOR,
        captured ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL
    );
}
