
#pragma once

#include <glm/glm.hpp>

class Camera
{
public:
    Camera();

    // Position and orientation
    void setPosition(const glm::vec3& position);
    void setTarget(const glm::vec3& target);
    void setUp(const glm::vec3& up);

    void move(const glm::vec3& offset);
    void rotate(float yawOffset, float pitchOffset);

    // Direction vectors
    const glm::vec3& getPosition() const { return position; }
    const glm::vec3& getTarget() const { return target; }
    const glm::vec3& getForward() const { return forward; }
    const glm::vec3& getRight() const { return right; }
    const glm::vec3& getUp() const { return cameraUp; }

    float getYaw() const { return yaw; }
    float getPitch() const { return pitch; }

    // Perspective settings
    void setPerspective(
        float fovDegrees,
        float aspectRatio,
        float nearPlane,
        float farPlane
    );

    void setAspectRatio(float aspectRatio);

    // Matrix access
    const glm::mat4& getViewMatrix() const;
    const glm::mat4& getProjectionMatrix() const;
    const glm::mat4& getViewProjectionMatrix() const;

private:
    void updateVectors();
    void updateViewMatrix() const;
    void updateProjectionMatrix() const;

    glm::vec3 position{ 0.0f, 0.0f, 3.0f };
    glm::vec3 target{ 0.0f, 0.0f, 0.0f };

    glm::vec3 worldUp{ 0.0f, 1.0f, 0.0f };
    glm::vec3 forward{ 0.0f, 0.0f, -1.0f };
    glm::vec3 right{ 1.0f, 0.0f, 0.0f };
    glm::vec3 cameraUp{ 0.0f, 1.0f, 0.0f };

    float yaw = -90.0f;
    float pitch = 0.0f;

    float fovDegrees = 45.0f;
    float aspectRatio = 16.0f / 9.0f;
    float nearPlane = 0.1f;
    float farPlane = 100.0f;

    mutable glm::mat4 viewMatrix{ 1.0f };
    mutable glm::mat4 projectionMatrix{ 1.0f };
    mutable glm::mat4 viewProjectionMatrix{ 1.0f };

    mutable bool viewDirty = true;
    mutable bool projectionDirty = true;
    mutable bool viewProjectionDirty = true;
};
