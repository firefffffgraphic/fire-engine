
#pragma once

#include <chrono>
#include <cstdint>
#include <string>

class VulkanWindow;

class VulkanProfiler
{
public:
    VulkanProfiler();
    explicit VulkanProfiler(bool showPresentationFps = true);

    void beginCpuFrame();
    void endCpuFrame();

    void recordRenderedFrame();
    void recordPresentedFrame();

    void addGpuTimeSample(double milliseconds);

    void recordMatrixGenerationTime(double milliseconds);
    void recordUploadTime(double milliseconds);
    void recordCommandRecordingTime(double milliseconds);
    void recordSubmissionTime(double milliseconds);

    void updateWindowTitle(VulkanWindow& window);

private:
    using Clock = std::chrono::steady_clock;

    static double smooth(double previous, double current);

    Clock::time_point cpuStartTime;
    Clock::time_point fpsIntervalStart;
    Clock::time_point titleUpdateTime;

    uint32_t renderedFrames = 0;
    uint32_t presentedFrames = 0;
    bool showPresentationFps = true;

    double renderFps = 0.0;
    double presentFps = 0.0;

    double cpuTimeMs = 0.0;
    double gpuTimeMs = 0.0;

    double matrixGenerationMs = 0.0;
    double uploadMs = 0.0;
    double commandRecordingMs = 0.0;
    double submissionMs = 0.0;

    bool hasFps = false;
    bool hasCpuTime = false;
    bool hasGpuTime = false;

    bool hasMatrixGeneration = false;
    bool hasUpload = false;
    bool hasCommandRecording = false;
    bool hasSubmission = false;

    std::string lastTitle;
};
