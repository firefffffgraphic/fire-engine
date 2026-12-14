#pragma once

#include "Camera.h"

#include <GLFW/glfw3.h>
#include <glm/glm.hpp>

class InspectorCameraController
{
public:
    explicit InspectorCameraController(
        Camera& camera,
        GLFWwindow* window,
        const glm::vec3& target = glm::vec3(0.0f)
    );

    ~InspectorCameraController();

    InspectorCameraController(const InspectorCameraController&) = delete;
    InspectorCameraController& operator=(const InspectorCameraController&) = delete;

    void update(float deltaTime);
    void setEnabled(bool enabled);

    void setOrbitSpeed(float speed);
    void setPanSpeed(float speed);
    void setDollySpeed(float speed);
    void setZoomSpeed(float speed);

    bool isEnabled() const { return enabled; }

private:
    static void scrollCallback(
        GLFWwindow* window,
        double xOffset,
        double yOffset
    );

    void processMouse();
    void processZoom();

    void orbit(float deltaX, float deltaY);
    void pan(float deltaX, float deltaY);
    void dolly(float deltaY);

    void updateCameraPosition();

    Camera& camera;
    GLFWwindow* window = nullptr;

    glm::vec3 orbitTarget{ 0.0f };

    float distance = 8.0f;

    float orbitSpeed = 0.3f;
    float panSpeed = 0.0015f;
    float dollySpeed = 0.01f;
    float zoomSpeed = 0.12f;

    double lastMouseX = 0.0;
    double lastMouseY = 0.0;
    double scrollDelta = 0.0;

    bool firstMouse = true;
    bool enabled = true;

    bool leftMouseWasPressed = false;
    bool middleMouseWasPressed = false;
    bool rightMouseWasPressed = false;

    GLFWscrollfun previousScrollCallback = nullptr;

    static InspectorCameraController* activeController;
};