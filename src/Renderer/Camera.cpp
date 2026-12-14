
#include "Camera.h"

#include <glm/gtc/matrix_transform.hpp>
#include <glm/geometric.hpp>

#include <algorithm>
#include <cmath>

Camera::Camera()
{
    glm::vec3 direction = glm::normalize(target - position);

    pitch = glm::degrees(
        std::asin(direction.y)
    );

    yaw = glm::degrees(
        std::atan2(direction.z, direction.x)
    );

    updateVectors();
}

void Camera::setPosition(const glm::vec3& newPosition)
{
    if (position == newPosition)
        return;

    position = newPosition;
    target = position + forward;

    viewDirty = true;
    viewProjectionDirty = true;
}

void Camera::setTarget(const glm::vec3& newTarget)
{
    if (target == newTarget)
        return;

    glm::vec3 direction = glm::normalize(newTarget - position);

    pitch = glm::degrees(
        std::asin(std::clamp(direction.y, -1.0f, 1.0f))
    );

    yaw = glm::degrees(
        std::atan2(direction.z, direction.x)
    );

    target = newTarget;

    updateVectors();
    viewDirty = true;
    viewProjectionDirty = true;
}

void Camera::setUp(const glm::vec3& newUp)
{
    if (worldUp == newUp)
        return;

    worldUp = glm::normalize(newUp);

    updateVectors();

    viewDirty = true;
    viewProjectionDirty = true;
}

void Camera::move(const glm::vec3& offset)
{
    if (offset == glm::vec3(0.0f))
        return;

    position += offset;
    target += offset;

    viewDirty = true;
    viewProjectionDirty = true;
}

void Camera::rotate(float yawOffset, float pitchOffset)
{
    yaw += yawOffset;
    pitch += pitchOffset;

    pitch = std::clamp(pitch, -89.0f, 89.0f);

    updateVectors();

    viewDirty = true;
    viewProjectionDirty = true;
}

void Camera::updateVectors()
{
    glm::vec3 direction;

    direction.x = std::cos(glm::radians(yaw)) *
        std::cos(glm::radians(pitch));

    direction.y = std::sin(glm::radians(pitch));

    direction.z = std::sin(glm::radians(yaw)) *
        std::cos(glm::radians(pitch));

    forward = glm::normalize(direction);

    right = glm::normalize(
        glm::cross(forward, worldUp)
    );

    cameraUp = glm::normalize(
        glm::cross(right, forward)
    );

    target = position + forward;
}

void Camera::setPerspective(
    float newFovDegrees,
    float newAspectRatio,
    float newNearPlane,
    float newFarPlane)
{
    fovDegrees = newFovDegrees;
    aspectRatio = newAspectRatio;
    nearPlane = newNearPlane;
    farPlane = newFarPlane;

    projectionDirty = true;
    viewProjectionDirty = true;
}

void Camera::setAspectRatio(float newAspectRatio)
{
    if (aspectRatio == newAspectRatio)
        return;

    aspectRatio = newAspectRatio;

    projectionDirty = true;
    viewProjectionDirty = true;
}

const glm::mat4& Camera::getViewMatrix() const
{
    if (viewDirty)
        updateViewMatrix();

    return viewMatrix;
}

const glm::mat4& Camera::getProjectionMatrix() const
{
    if (projectionDirty)
        updateProjectionMatrix();

    return projectionMatrix;
}

const glm::mat4& Camera::getViewProjectionMatrix() const
{
    if (viewProjectionDirty)
    {
        viewProjectionMatrix =
            getProjectionMatrix() * getViewMatrix();

        viewProjectionDirty = false;
    }

    return viewProjectionMatrix;
}

void Camera::updateViewMatrix() const
{
    viewMatrix = glm::lookAt(
        position,
        position + forward,
        cameraUp
    );

    viewDirty = false;
}

void Camera::updateProjectionMatrix() const
{
    projectionMatrix = glm::perspective(
        glm::radians(fovDegrees),
        aspectRatio,
        nearPlane,
        farPlane
    );

    // Vulkan framebuffer Y direction.
    projectionMatrix[1][1] *= -1.0f;

    projectionDirty = false;
}
