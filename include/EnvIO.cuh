#pragma once

#include "EventState.cuh"
#include "Cuda/DLPack.h"
#include "Cuda/KernelConfig.cuh"
#include "State/Events.cuh"
#include "State/GameState.cuh"
#include "State/Workspace.cuh"

struct ArenaMesh;

// --- DLPack capsule helpers ---

DLManagedTensor* makeFloatTensor(
    void* data,
    int64_t* shape,
    int ndim,
    int deviceId = 0);

DLManagedTensor* makeIntTensor(
    void* data,
    int64_t* shape,
    int ndim,
    int deviceId = 0);

DLManagedTensor* makeBoolTensor(
    void* data,
    int64_t* shape,
    int ndim,
    int deviceId = 0);

// --- EnvIO ---

// Owns device I/O buffers - DLPack accessors return non-owning views
class EnvIO
{
private:
    float* d_obs = nullptr;
    float* d_transitionObs = nullptr;
    float* d_state = nullptr;
    float* d_transitionState = nullptr;
    float* d_rewards = nullptr;
    bool*  d_dones = nullptr;
    int*   d_scoreDifference = nullptr;
    int*   d_episodeTicks = nullptr;
    int*   d_transitionScoreDifference = nullptr;
    int*   d_transitionEpisodeTicks = nullptr;
    bool*  d_overtime = nullptr;
    bool*  d_transitionOvertime = nullptr;
    bool*  d_transitionCarTouches = nullptr;

    DiscreteControls* d_actions = nullptr;
    ContinuousControls* d_continuousActions = nullptr;

    int64_t obsShape[3];
    int64_t stateShape[2];
    int64_t actShape[3];
    int64_t rewardShape[1];
    int64_t doneShape[1];
    int64_t carTouchShape[2];

    int  nSim;
    int  nCars;
    int  obsDim;
    int  stateDim;
    int  actDim;
    int  maxTicks = REGULATION_TICKS;
    int  overtimeTimeoutTicks = REGULATION_TICKS;
    int  noTouchTimeoutTicks = 0;
    bool invertOrange;
    bool normalize;
    bool previousControls;
    bool boostPadTimers;

    cudaStream_t stream;
    KernelConfig perSimConfig;
    KernelConfig perAgentConfig;

    KernelConfig packObsConfig;
    KernelConfig packStateConfig;

public:
    EventState events;

    EnvIO(
        int nSim,
        int nCars,
        cudaStream_t stream,
        bool invertOrange,
        bool normalize,
        bool previousControls = false,
        int frameskip = 1,
        bool captureBallTouches = false,
        bool captureEvents = false,
        bool boostPadTimers = false);
    ~EnvIO();

    // Pack state into observation buffer
    void packObs(GameState* d_state, const bool* resetMask = nullptr);
    void packTransitionObs(GameState* d_state, const bool* mask = nullptr);

    // Pack canonical state before and after same-step autoreset
    void packState(GameState* d_state, const bool* resetMask = nullptr);
    void packTransitionState(GameState* d_state, int touchWindow);

    // Pack rewards and dones
    void packRewardsDones(GameState* d_state, int touchWindow = 1);
    void packRawMatchState(GameState* d_state, const bool* resetMask = nullptr);

    // DLPack accessors (caller owns the capsule)
    DLManagedTensor* getObsTensor();
    DLManagedTensor* getTransitionObsTensor();
    DLManagedTensor* getStateTensor();
    DLManagedTensor* getTransitionStateTensor();
    DLManagedTensor* getActionsTensor();
    DLManagedTensor* getRewardsTensor();
    DLManagedTensor* getDonesTensor();
    DLManagedTensor* getScoreDifferenceTensor();
    DLManagedTensor* getEpisodeTicksTensor();
    DLManagedTensor* getTransitionScoreDifferenceTensor();
    DLManagedTensor* getTransitionEpisodeTicksTensor();
    DLManagedTensor* getOvertimeTensor();
    DLManagedTensor* getTransitionOvertimeTensor();
    DLManagedTensor* getTransitionCarTouchesTensor();

    const bool* getDones() const { return d_dones; }

    // Copy external actions into internal buffer
    void setActions(const int32_t* src);
    void setContinuousActions(const float* src);

    const DiscreteControls* getActions() const { return d_actions; }
    const ContinuousControls* getContinuousActions() const
    {
        return d_continuousActions;
    }

    // Set state from contiguous device buffers
    void setBall(
        GameState* d_state,
        const float* pos,
        const float* vel,
        const float* ang,
        const int64_t* simulationIndices = nullptr,
        int nSelected = -1,
        const bool* resetMask = nullptr,
        bool primeContacts = true,
        const int64_t* sourceIndices = nullptr,
        int bankSize = -1);

    void primeRestoredContacts(GameState* d_state,
        const int64_t* simulationIndices, int nSelected, const bool* resetMask);

    void setCar(
        GameState* d_state,
        Workspace* d_space,
        ArenaMesh* d_arena,
        const float* pos,
        const float* rot,
        const float* vel,
        const float* ang,
        const void* demoed,
        bool byteDemoed,
        const float* boost = nullptr,
        const float* internalState = nullptr,
        const int64_t* simulationIndices = nullptr,
        int nSelected = -1,
        const bool* resetMask = nullptr,
        const int64_t* sourceIndices = nullptr,
        int bankSize = -1);
    void setMatchState(GameState* d_state, const int32_t* blueScore,
        const int32_t* orangeScore, const int32_t* episodeTicks,
        const int64_t* simulationIndices = nullptr, int nSelected = -1,
        const bool* resetMask = nullptr,
        const int64_t* sourceIndices = nullptr, int bankSize = -1);
    void resetBoostPads(GameState* d_state,
        const int64_t* simulationIndices = nullptr, int nSelected = -1,
        const bool* resetMask = nullptr);

    // Properties
    int getObsDim() const { return obsDim; }
    int getActDim() const { return actDim; }

    int getMaxTicks() const { return maxTicks; }
    void setMaxTicks(int ticks) { maxTicks = ticks; }
    int getOvertimeTimeoutTicks() const { return overtimeTimeoutTicks; }
    void setOvertimeTimeoutTicks(int ticks) { overtimeTimeoutTicks = ticks; }
    int getNoTouchTimeoutTicks() const { return noTouchTimeoutTicks; }
    void setNoTouchTimeoutTicks(int ticks) { noTouchTimeoutTicks = ticks; }
};
