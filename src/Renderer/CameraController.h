
#pragma once

#include "Camera.h"

struct GLFWwindow;

class CameraController
{
public:
    explicit CameraController(Camera& camera, GLFWwindow* window);
    ~CameraController();

    CameraController(const CameraController&) = delete;
    CameraController& operator=(const CameraController&) = delete;

    void update(float deltaTime);

    void setMovementSpeed(float speed);
    void setFastMovementMultiplier(float multiplier);
    void setMouseSensitivity(float sensitivity);

    void setMouseCaptured(bool captured);
    bool isMouseCaptured() const { return mouseCaptured; }

private:
    void processKeyboard(float deltaTime);
    void processMouse();

    Camera& camera;
    GLFWwindow* window = nullptr;

    float movementSpeed = 5.0f;
    float fastMovementMultiplier = 3.0f;
    float mouseSensitivity = 0.1f;

    bool mouseCaptured = false;
    bool firstMouse = true;

    bool escapeWasPressed = false;
    bool leftMouseWasPressed = false;

    double lastMouseX = 0.0;
    double lastMouseY = 0.0;
};
