#include "EnvIO.cuh"
#include "Physics/CarArena/BroadPhase.cuh"
#include "Physics/CarBall/Contact.cuh"
#include "Physics/Observations.cuh"
#include "Physics/SuspensionRaycast.cuh"
#include "RLConstants.cuh"

#include <stdexcept>

// --- DLPack capsule helpers ---

// Wrap device pointer as non-owning DLPack view
DLManagedTensor* makeFloatTensor(
    void* data,
    int64_t* shape,
    int ndim,
    int deviceId)
{
    auto* tensor = new DLManagedTensor{};
    tensor->dl_tensor.data = data;
    tensor->dl_tensor.device = { CARL_DL_DEVICE, deviceId };
    tensor->dl_tensor.ndim = ndim;
    tensor->dl_tensor.dtype = { kDLFloat, 32, 1 };
    tensor->dl_tensor.shape = shape;
    tensor->dl_tensor.strides = nullptr;
    tensor->dl_tensor.byte_offset = 0;
    tensor->manager_ctx = nullptr;
    tensor->deleter = [](DLManagedTensor* self) { delete self; };

    return tensor;
}

DLManagedTensor* makeIntTensor(
    void* data,
    int64_t* shape,
    int ndim,
    int deviceId)
{
    auto* tensor = makeFloatTensor(data, shape, ndim, deviceId);
    tensor->dl_tensor.dtype = { kDLInt, 32, 1 };
    return tensor;
}

DLManagedTensor* makeBoolTensor(
    void* data,
    int64_t* shape,
    int ndim,
    int deviceId)
{
    auto* tensor = makeFloatTensor(data, shape, ndim, deviceId);
    tensor->dl_tensor.dtype = { kDLBool, 8, 1 };
    return tensor;
}

// --- Packing kernels ---

namespace
{
struct BallInput
{
    const float* position;
    const float* velocity;
    const float* angularVelocity;
};

struct CarInput
{
    const float* position;
    const float* rotation;
    const float* velocity;
    const float* angularVelocity;
    const void* demoed;
    bool byteDemoed;
    const float* boost;
    const float* internalState;
};

}

// Rows are staged in shared memory so the block's global writes coalesce
struct StagedRow
{
    float* base;
    int stride;

    CARL_D CARL_FI float& operator[](int i) const { return base[i * stride]; }
};

inline int stagedRowsPerBlock(int dim)
{
    const int rows = 12288 / dim - 1;
    if (rows < 1) throw std::runtime_error("CARL: packed row too large to stage");
    return rows < 32 ? rows : 32;
}

inline size_t stagedBytes(int rows, int dim)
{
    return (size_t)(rows + 1) * dim * sizeof(float);
}

CARL_D CARL_FI StagedRow stagedRow(float* stage)
{
    return { stage + threadIdx.x, (int)blockDim.x + 1 };
}

CARL_D CARL_FI void flushStagedRows(
    const float* __restrict__ stage,
    float* __restrict__ out,
    int rowStart,
    int rowCount,
    int dim,
    const bool* __restrict__ mask,
    int rowsPerSim)
{
    __syncthreads();

    const int stride = blockDim.x + 1;
    float* rows = out + (size_t)rowStart * dim;

    for (int k = threadIdx.x; k < rowCount * dim; k += blockDim.x)
    {
        const int row = k / dim;
        if (mask && !mask[(rowStart + row) / rowsPerSim]) continue;

        rows[k] = stage[(k - row * dim) * stride + row];
    }
}

__global__ void packObsKernel(
    GameState* __restrict__ state,
    float* __restrict__ obs,
    const bool* __restrict__ mask,
    bool invertOrange,
    bool normalize,
    bool previousControls,
    bool boostPadTimers)
{
    extern __shared__ float stage[];

    const int nCars = state->nCars;
    const int nAgents = state->nTotalCars;
    const int rowStart = blockIdx.x * blockDim.x;
    const int agentIdx = rowStart + threadIdx.x;
    const int obsDim = observationDim(nCars, previousControls);

    const bool active = agentIdx < nAgents && (!mask || mask[agentIdx / nCars]);
    if (mask && !__syncthreads_or(active)) return;

    if (active)
    {
        const int simIdx = agentIdx / nCars;
        const StagedRow row = stagedRow(stage);

        packObservations(
            state, simIdx, agentIdx % nCars,
            nCars, invertOrange, row, previousControls, boostPadTimers);

        if (normalize)
        {
            normalizeObservations(row, nCars);
        }
    }

    const int rowCount = min((int)blockDim.x, nAgents - rowStart);
    flushStagedRows(stage, obs, rowStart, rowCount, obsDim, mask, nCars);
}

__global__ void packStateKernel(
    GameState* __restrict__ state,
    float* __restrict__ output,
    int nSim,
    int nCars,
    int touchWindow,
    const bool* __restrict__ resetMask)
{
    extern __shared__ float stage[];

    const int rowStart = blockIdx.x * blockDim.x;
    const int simIdx = rowStart + threadIdx.x;
    const int stateDim = packedStateDim(nCars);

    const bool active = simIdx < nSim && (!resetMask || resetMask[simIdx]);
    if (resetMask && !__syncthreads_or(active)) return;

    if (active)
    {
        packState(state, simIdx, nCars, touchWindow, stagedRow(stage));
    }

    const int rowCount = min((int)blockDim.x, nSim - rowStart);
    flushStagedRows(stage, output, rowStart, rowCount, stateDim, resetMask, 1);
}

__global__ void packStepTransitionKernel(
    GameState* __restrict__ state,
    float* __restrict__ rewards,
    bool* __restrict__ dones,
    int* __restrict__ score,
    int* __restrict__ ticks,
    bool* __restrict__ overtime,
    bool* __restrict__ carTouches,
    int maxTicks,
    int overtimeTimeoutTicks,
    int noTouchTimeoutTicks,
    int touchWindow)
{
    const int simIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (simIdx >= state->nSim) return;

    packRewards(state, simIdx, rewards);
    packDones(
        state, simIdx, maxTicks, overtimeTimeoutTicks,
        noTouchTimeoutTicks, dones);

    const GoalState goal = state->goals[simIdx];
    score[simIdx] = goal.blueScore - goal.orangeScore;
    ticks[simIdx] = state->episodeTicks[simIdx];
    overtime[simIdx] = goal.overtime;

    const int nCars = state->nCars;
    const int carBase = simIdx * nCars;
    const int cutoff = state->tickCount - touchWindow;

    for (int c = 0; c < nCars; c++)
    {
        const int carIdx = carBase + c;
        carTouches[carIdx] = state->cars.ballContactTick[carIdx] > cutoff;
    }
}

__global__ void packRawMatchStateKernel(
    GameState* __restrict__ state,
    int* __restrict__ score,
    int* __restrict__ ticks,
    bool* __restrict__ overtime,
    const bool* __restrict__ resetMask)
{
    const int simIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (simIdx >= state->nSim) return;
    if (resetMask && !resetMask[simIdx]) return;

    const GoalState goal = state->goals[simIdx];
    score[simIdx] = goal.blueScore - goal.orangeScore;
    ticks[simIdx] = state->episodeTicks[simIdx];
    overtime[simIdx] = goal.overtime;
}

__global__ void setBallKernel(
    GameState* __restrict__ state,
    BallInput input,
    const int64_t* __restrict__ indices,
    int nSelected,
    const bool* __restrict__ resetMask,
    const int64_t* __restrict__ sourceIndices,
    int bankSize)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nSelected) return;
    if (resetMask && !resetMask[idx]) return;

    const int64_t targetSimIdx64 = indices ? indices[idx] : idx;
    if (targetSimIdx64 < 0 || targetSimIdx64 >= state->nSim) return;

    const int64_t srcSimIdx64 = sourceIndices ? sourceIndices[idx] : idx;
    if (srcSimIdx64 < 0 || srcSimIdx64 >= bankSize) return;

    const int targetSimIdx = static_cast<int>(targetSimIdx64);
    const int64_t offset = srcSimIdx64 * 3;

    state->ball.pos[targetSimIdx] = {
        input.position[offset], input.position[offset + 1], input.position[offset + 2]
    };

    state->ball.vel[targetSimIdx] = {
        input.velocity[offset], input.velocity[offset + 1], input.velocity[offset + 2]
    };

    state->ball.ang[targetSimIdx] = {
        input.angularVelocity[offset],
        input.angularVelocity[offset + 1],
        input.angularVelocity[offset + 2]
    };

    state->ball.imp[targetSimIdx] = Vec3::zero();
}

__global__ void setCarKernel(
    GameState* __restrict__ state,
    Workspace* __restrict__ space,
    CarInput input,
    const int64_t* __restrict__ indices,
    int nSelected,
    const bool* __restrict__ resetMask,
    const int64_t* __restrict__ sourceIndices,
    int bankSize)
{
    const int nCars = state->nCars;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nSelected * nCars) return;

    const int simSlot = idx / nCars;
    if (resetMask && !resetMask[simSlot]) return;

    const int localCarIdx = idx % nCars;
    const int64_t targetSimIdx64 = indices ? indices[simSlot] : simSlot;

    if (targetSimIdx64 < 0 || targetSimIdx64 >= state->nSim) return;

    const int64_t srcSimIdx64 = sourceIndices ? sourceIndices[simSlot] : simSlot;
    if (srcSimIdx64 < 0 || srcSimIdx64 >= bankSize) return;

    const int carIdx = static_cast<int>(targetSimIdx64) * nCars + localCarIdx;
    const int64_t srcCarIdx = srcSimIdx64 * nCars + localCarIdx;

    const int64_t vecOffset = srcCarIdx * 3;
    const int64_t rotOffset = srcCarIdx * 4;
    const float previousBoost = state->cars.internal[carIdx].boost;

    const Vec3 carPos = {
        input.position[vecOffset], input.position[vecOffset + 1], input.position[vecOffset + 2]
    };

    const Quat carRot = {
        input.rotation[rotOffset], input.rotation[rotOffset + 1],
        input.rotation[rotOffset + 2], input.rotation[rotOffset + 3]
    };

    const int isDemoed = input.byteDemoed
        ? static_cast<const uint8_t*>(input.demoed)[srcCarIdx]
        : static_cast<const int32_t*>(input.demoed)[srcCarIdx];

    state->cars.pos[carIdx] = carPos;
    state->cars.rot[carIdx] = carRot;

    state->cars.vel[carIdx] = {
        input.velocity[vecOffset],
        input.velocity[vecOffset + 1],
        input.velocity[vecOffset + 2]
    };

    state->cars.ang[carIdx] = {
        input.angularVelocity[vecOffset],
        input.angularVelocity[vecOffset + 1],
        input.angularVelocity[vecOffset + 2]
    };

    state->cars.cen[carIdx] = carPos + carRot.toWorld(CAR_OFFSETS);
    state->cars.imp[carIdx] = Vec3::zero();
    state->cars.isDemoed[carIdx] = isDemoed != 0;
    state->cars.demoRespawnTimer[carIdx] = isDemoed 
        ? DEMO_RESPAWN_TIME + PHYS_DT : 0.f;
    state->cars.carContactIdx[carIdx] = -1;
    state->cars.carContactCooldown[carIdx] = 0.f;
    state->cars.ballHitTick[carIdx] = -1;
    state->cars.ballContactTick[carIdx] = -1;
    state->cars.controls[carIdx] = {};

    if (input.internalState)
    {
        const int64_t offset = srcCarIdx * CAR_INTERNAL_SIZE;
        const float* values = input.internalState + offset;
        CarInternalState internal{};

        internal.isOnGround = values[CAR_INT_ON_GROUND] != 0.f;
        internal.airTimeSinceJump = values[CAR_INT_AIR_TIME_SINCE_JUMP];
        internal.handbrakeVal = values[CAR_INT_HANDBRAKE];
        internal.hasJumped = values[CAR_INT_HAS_JUMPED] != 0.f;
        internal.isJumping = values[CAR_INT_IS_JUMPING] != 0.f;
        internal.lastJump = values[CAR_INT_LAST_JUMP] != 0.f;
        internal.jumpTime = values[CAR_INT_JUMP_TIME];
        internal.hasDoubleJumped = values[CAR_INT_HAS_DOUBLE_JUMPED] != 0.f;
        internal.hasFlipped = values[CAR_INT_HAS_FLIPPED] != 0.f;
        internal.isFlipping = values[CAR_INT_IS_FLIPPING] != 0.f;
        internal.flipTime = values[CAR_INT_FLIP_TIME];
        internal.isAutoFlipping = values[CAR_INT_IS_AUTO_FLIPPING] != 0.f;
        internal.autoFlipTimer = values[CAR_INT_AUTO_FLIP_TIMER];
        internal.autoFlipTorqueScale = values[CAR_INT_AUTO_FLIP_TORQUE_SCALE];
        internal.flipRelTorque = {
            values[CAR_INT_FLIP_TORQUE_X],
            values[CAR_INT_FLIP_TORQUE_Y],
            values[CAR_INT_FLIP_TORQUE_Z]
        };
        internal.isBoosting = values[CAR_INT_IS_BOOSTING] != 0.f;
        internal.boostingTime = values[CAR_INT_BOOSTING_TIME];
        internal.boost = input.boost
            ? fminf(BOOST_MAX, fmaxf(0.f, input.boost[srcCarIdx]))
            : previousBoost;

        state->cars.internal[carIdx] = internal;
    }

    else if (input.boost)
    {
        state->cars.internal[carIdx].boost = fminf(
            BOOST_MAX, fmaxf(0.f, input.boost[srcCarIdx]));
    }

    // The saved latch is the previous jump input, even when the remaining
    // previous controls are unavailable. Expose that known history faithfully.
    state->cars.controls[carIdx].jump = state->cars.internal[carIdx].lastJump;

    space->susp.brakeFactor[carIdx] = 0.f;
    space->susp.brakeFactorPrev[carIdx] = 0.f;
    space->susp.throttleVal[carIdx] = 0.f;
    space->susp.rawThrottle[carIdx] = 0.f;
    space->susp.handbrakeVal[carIdx] = input.internalState
        ? input.internalState[srcCarIdx * CAR_INTERNAL_SIZE + CAR_INT_HANDBRAKE]
        : 0.f;
    space->susp.steerAngle[carIdx] = 0.f;
    space->susp.jumpImpulse[carIdx] = Vec3::zero();
    space->susp.engineDrive[carIdx] = 0.f;
    space->susp.engineDrivePrev[carIdx] = 0.f;
    space->bp.numTris[carIdx] = 0;
    space->ctHit.carHitCount[carIdx] = 0;
    space->ctMan.count[carIdx] = 0;

    for (int pair = 0; pair < MAX_CAR_TRI_PAIRS; pair++)
    {
        space->ctNrw.conPairCount[carIdx * MAX_CAR_TRI_PAIRS + pair] = 0;
    }

    for (int wheel = 0; wheel < NUM_WHEELS; wheel++)
    {
        const int wheelIdx = carIdx * NUM_WHEELS + wheel;
        state->cars.wheelContact[wheelIdx] = 0;
        space->susp.latFrictionPrev[wheelIdx] = 0.f;
        space->susp.lonFrictionPrev[wheelIdx] = 0.f;
    }

    if (localCarIdx == 0)
    {
        const int pairBase = static_cast<int>(targetSimIdx64)
            * space->ccMan.maxPairsPerSim;

        for (int pair = 0; pair < space->ccMan.maxPairsPerSim; pair++)
        {
            space->ccMan.count[pairBase + pair] = 0;
        }
    }
}

__global__ void setMatchStateKernel(GameState* state, const int32_t* blue,
    const int32_t* orange, const int32_t* ticks, const int64_t* indices,
    int nSelected, const bool* resetMask,
    const int64_t* sourceIndices, int bankSize)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nSelected) return;
    if (resetMask && !resetMask[idx]) return;

    const int64_t target = indices ? indices[idx] : idx;
    if (target < 0 || target >= state->nSim) return;

    const int64_t src = sourceIndices ? sourceIndices[idx] : idx;
    if (src < 0 || src >= bankSize) return;

    state->goals[target].blueScore = blue[src];
    state->goals[target].orangeScore = orange[src];
    state->goals[target].lastScorer = 0;
    state->goals[target].overtime = false;
    state->episodeTicks[target] = ticks[src];
}

__global__ void resetBoostPadsKernel(
    GameState* __restrict__ state,
    const int64_t* __restrict__ indices,
    int nSelected,
    const bool* __restrict__ resetMask)
{
    const int source = blockIdx.x * blockDim.x + threadIdx.x;
    if (source >= nSelected) return;
    if (resetMask && !resetMask[source]) return;

    const int64_t target = indices ? indices[source] : source;
    if (target < 0 || target >= state->nSim) return;

    const int offset = static_cast<int>(target) * NUM_BOOST_PADS;
    for (int pad = 0; pad < NUM_BOOST_PADS; pad++)
    {
        state->boostPadCooldowns[offset + pad] = 0.f;
    }
}

__global__ void primeBallContactsKernel(
    GameState* state, const int64_t* indices, int nSelected,
    EventBuffer events, const bool* resetMask)
{
    const int source = blockIdx.x * blockDim.x + threadIdx.x;
    if (source >= nSelected * state->nCars) return;
    const int sim = source / state->nCars;
    if (resetMask && !resetMask[sim]) return;
    const int64_t target = indices ? indices[sim] : sim;
    if (target < 0 || target >= state->nSim) return;
    const int localCar = source % state->nCars;
    const int car = static_cast<int>(target) * state->nCars + localCar;
    const bool touching = !state->cars.isDemoed[car] && sphereOBBContact(
        Vec3::ldg(state->ball.pos[target]), Vec3::ldg(state->cars.cen[car]),
        Quat::ldg(state->cars.rot[car])).hit;
    state->cars.ballContactTick[car] = touching ? state->tickCount : -1;
    if (localCar == 0) events.invalidate(static_cast<int>(target));
}

void EnvIO::primeRestoredContacts(GameState* state,
    const int64_t* indices, int nSelected, const bool* resetMask)
{
    if (!events.touchesEnabled() && !events.enabled()) return;
    primeBallContactsKernel<<<perAgentConfig.gridDim, perAgentConfig.blockDim, 0, stream>>>(
        state, indices, nSelected, events.buffer(), resetMask);
    CUDA_CHECK(cudaGetLastError());
}

// --- EnvIO ---

EnvIO::EnvIO(
    int nSim,
    int nCars,
    cudaStream_t stream,
    bool invertOrange,
    bool normalize,
    bool previousControls,
    int frameskip,
    bool captureBallTouches,
    bool captureEvents,
    bool boostPadTimers)
    : nSim(nSim)
    , nCars(nCars)
    , obsDim(observationDim(nCars, previousControls))
    , stateDim(packedStateDim(nCars))
    , actDim(nCars * ACT_PER_CAR)
    , invertOrange(invertOrange)
    , normalize(normalize)
    , previousControls(previousControls)
    , boostPadTimers(boostPadTimers)
    , stream(stream)
    , events(nSim, nCars, frameskip, stream, captureEvents, captureBallTouches)
{
    obsShape[0] = nSim;
    obsShape[1] = nCars;
    obsShape[2] = obsDim;
    stateShape[0] = nSim;
    stateShape[1] = stateDim;
    actShape[0] = nSim;
    actShape[1] = nCars;
    actShape[2] = ACT_PER_CAR;
    rewardShape[0] = nSim;
    doneShape[0] = nSim;
    carTouchShape[0] = nSim;
    carTouchShape[1] = nCars;

    CUDA_CHECK(cudaMalloc(&d_obs, nSim * nCars * obsDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_transitionObs, nSim * nCars * obsDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_state, nSim * stateDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_transitionState, nSim * stateDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_actions, nSim * nCars * sizeof(DiscreteControls)));
    CUDA_CHECK(cudaMalloc(&d_continuousActions,
        nSim * nCars * sizeof(ContinuousControls)));
    CUDA_CHECK(cudaMalloc(&d_rewards, nSim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dones, nSim * sizeof(bool)));
    CUDA_CHECK(cudaMalloc(&d_scoreDifference, nSim * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_episodeTicks, nSim * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_transitionScoreDifference, nSim * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_transitionEpisodeTicks, nSim * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_overtime, nSim * sizeof(bool)));
    CUDA_CHECK(cudaMalloc(&d_transitionOvertime, nSim * sizeof(bool)));
    CUDA_CHECK(cudaMalloc(&d_transitionCarTouches, nSim * nCars * sizeof(bool)));

    perSimConfig.setBlockDim(128)
        .setGridFromThreads(nSim)
        .setStream(stream);

    perAgentConfig.setBlockDim(128)
        .setGridFromThreads(nSim * nCars)
        .setStream(stream);

    const int obsRows = stagedRowsPerBlock(obsDim);
    packObsConfig.setBlockDim(obsRows)
        .setGridFromThreads(nSim * nCars)
        .setSharedBytes(stagedBytes(obsRows, obsDim))
        .setStream(stream);

    const int stateRows = stagedRowsPerBlock(stateDim);
    packStateConfig.setBlockDim(stateRows)
        .setGridFromThreads(nSim)
        .setSharedBytes(stagedBytes(stateRows, stateDim))
        .setStream(stream);

}

EnvIO::~EnvIO()
{
    CUDA_CHECK(cudaFree(d_obs));
    CUDA_CHECK(cudaFree(d_transitionObs));
    CUDA_CHECK(cudaFree(d_state));
    CUDA_CHECK(cudaFree(d_transitionState));
    CUDA_CHECK(cudaFree(d_actions));
    CUDA_CHECK(cudaFree(d_continuousActions));
    CUDA_CHECK(cudaFree(d_rewards));
    CUDA_CHECK(cudaFree(d_dones));
    CUDA_CHECK(cudaFree(d_scoreDifference));
    CUDA_CHECK(cudaFree(d_episodeTicks));
    CUDA_CHECK(cudaFree(d_transitionScoreDifference));
    CUDA_CHECK(cudaFree(d_transitionEpisodeTicks));
    CUDA_CHECK(cudaFree(d_overtime));
    CUDA_CHECK(cudaFree(d_transitionOvertime));
    CUDA_CHECK(cudaFree(d_transitionCarTouches));
}

void EnvIO::packState(GameState* d_gameState, const bool* resetMask)
{
    packStateConfig.launch(packStateKernel,
        d_gameState, d_state, nSim, nCars, 1, resetMask);
}

void EnvIO::packTransitionState(GameState* d_gameState, int touchWindow)
{
    packStateConfig.launch(packStateKernel,
        d_gameState, d_transitionState, nSim, nCars, touchWindow,
        (const bool*)nullptr);
}

void EnvIO::packObs(GameState* d_state, const bool* resetMask)
{
    packObsConfig.launch(packObsKernel,
        d_state, d_obs, resetMask,
        invertOrange, normalize, previousControls, boostPadTimers);
}

void EnvIO::packTransitionObs(GameState* d_state, const bool* mask)
{
    packObsConfig.launch(packObsKernel,
        d_state, d_transitionObs, mask,
        invertOrange, normalize, previousControls, boostPadTimers);
}

void EnvIO::packRewardsDones(GameState* d_state, int touchWindow)
{
    packStepTransitionKernel<<<perSimConfig.gridDim,
        perSimConfig.blockDim, 0, stream>>>(
        d_state, d_rewards, d_dones,
        d_transitionScoreDifference, d_transitionEpisodeTicks,
        d_transitionOvertime, d_transitionCarTouches,
        maxTicks, overtimeTimeoutTicks, noTouchTimeoutTicks, touchWindow);

    CUDA_CHECK(cudaGetLastError());
}

void EnvIO::packRawMatchState(GameState* d_state, const bool* resetMask)
{
    packRawMatchStateKernel<<<perSimConfig.gridDim, perSimConfig.blockDim, 0, stream>>>(
        d_state, d_scoreDifference, d_episodeTicks, d_overtime, resetMask);

    CUDA_CHECK(cudaGetLastError());
}

DLManagedTensor* EnvIO::getObsTensor()
{
    return makeFloatTensor(d_obs, obsShape, 3);
}

DLManagedTensor* EnvIO::getTransitionObsTensor()
{
    return makeFloatTensor(d_transitionObs, obsShape, 3);
}

DLManagedTensor* EnvIO::getStateTensor()
{
    return makeFloatTensor(d_state, stateShape, 2);
}

DLManagedTensor* EnvIO::getTransitionStateTensor()
{
    return makeFloatTensor(d_transitionState, stateShape, 2);
}

DLManagedTensor* EnvIO::getActionsTensor()
{
    return makeIntTensor(d_actions, actShape, 3);
}

DLManagedTensor* EnvIO::getRewardsTensor()
{
    return makeFloatTensor(d_rewards, rewardShape, 1);
}

DLManagedTensor* EnvIO::getDonesTensor()
{
    return makeBoolTensor(d_dones, doneShape, 1);
}

DLManagedTensor* EnvIO::getScoreDifferenceTensor()
{
    return makeIntTensor(d_scoreDifference, doneShape, 1);
}

DLManagedTensor* EnvIO::getEpisodeTicksTensor()
{
    return makeIntTensor(d_episodeTicks, doneShape, 1);
}

DLManagedTensor* EnvIO::getTransitionScoreDifferenceTensor()
{
    return makeIntTensor(d_transitionScoreDifference, doneShape, 1);
}

DLManagedTensor* EnvIO::getTransitionEpisodeTicksTensor()
{
    return makeIntTensor(d_transitionEpisodeTicks, doneShape, 1);
}

DLManagedTensor* EnvIO::getOvertimeTensor()
{
    return makeBoolTensor(d_overtime, doneShape, 1);
}

DLManagedTensor* EnvIO::getTransitionOvertimeTensor()
{
    return makeBoolTensor(d_transitionOvertime, doneShape, 1);
}

DLManagedTensor* EnvIO::getTransitionCarTouchesTensor()
{
    return makeBoolTensor(d_transitionCarTouches, carTouchShape, 2);
}

// Copy external device action tensor into internal buffer (D2D, same stream)
void EnvIO::setActions(const int32_t* src)
{
    CUDA_CHECK(cudaMemcpyAsync(d_actions, src,
        nSim * actDim * sizeof(int32_t),
        cudaMemcpyDeviceToDevice, stream));
}

void EnvIO::setContinuousActions(const float* src)
{
    CUDA_CHECK(cudaMemcpyAsync(d_continuousActions, src,
        nSim * actDim * sizeof(float),
        cudaMemcpyDeviceToDevice, stream));
}

void EnvIO::setBall(
    GameState* d_state,
    const float* pos,
    const float* vel,
    const float* ang,
    const int64_t* simulationIndices,
    int nSelected,
    const bool* resetMask,
    bool primeContacts,
    const int64_t* sourceIndices,
    int bankSize)
{
    if (nSelected < 0) nSelected = nSim;
    if (nSelected == 0) return;
    if (bankSize < 0) bankSize = nSelected;

    const BallInput input = { pos, vel, ang };

    const KernelConfig config = KernelConfig{}
        .setBlockDim(128)
        .setGridFromThreads(nSelected)
        .setStream(stream);

    setBallKernel<<<config.gridDim, config.blockDim, 0, stream>>>(
        d_state, input, simulationIndices, nSelected, resetMask,
        sourceIndices, bankSize);

    CUDA_CHECK(cudaGetLastError());

    if (primeContacts) primeRestoredContacts(d_state, simulationIndices, nSelected, resetMask);
}

// Rebuild contacts after all car poses are restored.
__global__ void refreshRestoredCarContactsKernel(
    GameState* __restrict__ state,
    Workspace* __restrict__ space,
    ArenaMesh* __restrict__ arena,
    const int64_t* __restrict__ indices,
    int nSelected,
    const bool* __restrict__ resetMask)
{
    const int source = blockIdx.x * blockDim.x + threadIdx.x;

    if (source >= nSelected * state->nCars) return;

    const int sim = source / state->nCars;
    if (resetMask && !resetMask[sim]) return;

    const int64_t target = indices ? indices[sim] : sim;

    if (target < 0 || target >= state->nSim) return;

    const int car = static_cast<int>(target) * state->nCars + source % state->nCars;

    if (state->cars.isDemoed[car])
    {
        RayHit empty[NUM_WHEELS];
        initWheelHits(empty, WORLD_Z);
        storeWheelHits(space->susp, state, car, empty);
        state->cars.internal[car].isOnGround = false;
        return;
    }

    carArenaBroadPhase(state, space, arena, car);
    raycastCarSuspension(state, space, arena, car);
    int contacts = 0;

    for (int wheel = 0; wheel < NUM_WHEELS; wheel++)
    {
        contacts += state->cars.wheelContact[car * NUM_WHEELS + wheel] != 0;
    }

    state->cars.internal[car].isOnGround = contacts >= 3;
}

void EnvIO::setCar(
    GameState* d_state,
    Workspace* d_space,
    ArenaMesh* d_arena,
    const float* pos,
    const float* rot,
    const float* vel,
    const float* ang,
    const void* demoed,
    bool byteDemoed,
    const float* boost,
    const float* internalState,
    const int64_t* simulationIndices,
    int nSelected,
    const bool* resetMask,
    const int64_t* sourceIndices,
    int bankSize)
{
    if (nSelected < 0) nSelected = nSim;
    if (nSelected == 0) return;
    if (bankSize < 0) bankSize = nSelected;

    const CarInput input = {
        .position = pos,
        .rotation = rot,
        .velocity = vel,
        .angularVelocity = ang,
        .demoed = demoed,
        .byteDemoed = byteDemoed,
        .boost = boost,
        .internalState = internalState
    };

    const KernelConfig perCarConfig = KernelConfig{}
        .setBlockDim(256)
        .setGridFromThreads(nSelected * nCars)
        .setStream(stream);

    setCarKernel<<<perCarConfig.gridDim,
        perCarConfig.blockDim, 0, stream>>>(
        d_state, d_space, input, simulationIndices, nSelected, resetMask,
        sourceIndices, bankSize);
        
    CUDA_CHECK(cudaGetLastError());

    refreshRestoredCarContactsKernel<<<perCarConfig.gridDim,
        perCarConfig.blockDim, 0, stream>>>(
        d_state, d_space, d_arena, simulationIndices, nSelected, resetMask);
    CUDA_CHECK(cudaGetLastError());
    primeRestoredContacts(d_state, simulationIndices, nSelected, resetMask);
}

void EnvIO::setMatchState(
    GameState* d_state, const int32_t* blueScore,
    const int32_t* orangeScore, const int32_t* episodeTicks,
    const int64_t* simulationIndices, int nSelected, const bool* resetMask,
    const int64_t* sourceIndices, int bankSize)
{
    if (nSelected < 0) nSelected = nSim;
    if (nSelected == 0) return;
    if (bankSize < 0) bankSize = nSelected;

    const KernelConfig config = KernelConfig{}.setBlockDim(128)
        .setGridFromThreads(nSelected).setStream(stream);

    setMatchStateKernel<<<config.gridDim, config.blockDim, 0, stream>>>(
        d_state, blueScore, orangeScore, episodeTicks,
        simulationIndices, nSelected, resetMask, sourceIndices, bankSize);
        
    CUDA_CHECK(cudaGetLastError());
}

void EnvIO::resetBoostPads(
    GameState* d_state,
    const int64_t* simulationIndices,
    int nSelected,
    const bool* resetMask)
{
    if (nSelected < 0) nSelected = nSim;
    if (nSelected == 0) return;

    const KernelConfig config = KernelConfig{}
        .setBlockDim(32)
        .setGridFromThreads(nSelected)
        .setStream(stream);

    resetBoostPadsKernel<<<config.gridDim, config.blockDim, 0, stream>>>(
        d_state, simulationIndices, nSelected, resetMask);

    CUDA_CHECK(cudaGetLastError());
}
