
#include "VulkanProfiler.h"
#include "VulkanWindow.h"

#include <sstream>
#include <iomanip>

VulkanProfiler::VulkanProfiler()
{
    const auto now = Clock::now();

    cpuStartTime = now;
    fpsIntervalStart = now;
    titleUpdateTime = now;
}

VulkanProfiler::VulkanProfiler(bool showPresentationFps)
    : showPresentationFps(showPresentationFps)
{
}

double VulkanProfiler::smooth(
    double previous,
    double current
)
{
    constexpr double alpha = 0.1;

    if (previous == 0.0)
        return current;

    return previous * (1.0 - alpha) + current * alpha;
}

void VulkanProfiler::beginCpuFrame()
{
    cpuStartTime = Clock::now();
}

void VulkanProfiler::endCpuFrame()
{
    const auto now = Clock::now();

    const double milliseconds =
        std::chrono::duration<double, std::milli>(
            now - cpuStartTime
        ).count();

    cpuTimeMs = smooth(cpuTimeMs, milliseconds);
    hasCpuTime = true;
}

void VulkanProfiler::recordRenderedFrame()
{
    ++renderedFrames;
}

void VulkanProfiler::recordPresentedFrame()
{
    ++presentedFrames;
}

void VulkanProfiler::addGpuTimeSample(double milliseconds)
{
    gpuTimeMs = smooth(gpuTimeMs, milliseconds);
    hasGpuTime = true;
}

void VulkanProfiler::recordMatrixGenerationTime(double milliseconds)
{
    matrixGenerationMs = smooth(matrixGenerationMs, milliseconds);
    hasMatrixGeneration = true;
}

void VulkanProfiler::recordUploadTime(double milliseconds)
{
    uploadMs = smooth(uploadMs, milliseconds);
    hasUpload = true;
}

void VulkanProfiler::recordCommandRecordingTime(double milliseconds)
{
    commandRecordingMs = smooth(commandRecordingMs, milliseconds);
    hasCommandRecording = true;
}

void VulkanProfiler::recordSubmissionTime(double milliseconds)
{
    submissionMs = smooth(submissionMs, milliseconds);
    hasSubmission = true;
}

void VulkanProfiler::updateWindowTitle(VulkanWindow& window)
{
    const auto now = Clock::now();

    const double fpsElapsed =
        std::chrono::duration<double>(
            now - fpsIntervalStart
        ).count();

    if (fpsElapsed >= 0.5)
    {
        renderFps = static_cast<double>(renderedFrames) / fpsElapsed;

        if (showPresentationFps)
        {
            presentFps = static_cast<double>(presentedFrames) / fpsElapsed;
        }

        renderedFrames = 0;
        presentedFrames = 0;

        fpsIntervalStart = now;
        hasFps = true;
    }

    const double titleElapsed =
        std::chrono::duration<double>(
            now - titleUpdateTime
        ).count();

    if (titleElapsed < 0.25)
        return;

    titleUpdateTime = now;

    std::ostringstream title;

    title << std::fixed << std::setprecision(1);
    title << "FireEngine";

    if (hasFps)
    {
        title << " | Render: " << renderFps << " FPS";

        if (showPresentationFps)
        {
            title << " | Present: " << presentFps << " FPS";
        }
    }

    if (hasCpuTime)
        title << " | CPU: " << cpuTimeMs << " ms";

    if (hasGpuTime)
        title << " | GPU: " << gpuTimeMs << " ms";

    title << " | Matrix: "
        << (hasMatrixGeneration ? matrixGenerationMs : 0.0)
        << " ms";

    title << " | Upload: "
        << (hasUpload ? uploadMs : 0.0)
        << " ms";

    title << " | Record: "
        << (hasCommandRecording ? commandRecordingMs : 0.0)
        << " ms";

    title << " | Submit: "
        << (hasSubmission ? submissionMs : 0.0)
        << " ms";

    const std::string newTitle = title.str();

    if (newTitle != lastTitle)
    {
        window.setTitle(newTitle);
        lastTitle = newTitle;
    }
}