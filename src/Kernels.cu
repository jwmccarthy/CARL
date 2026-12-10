#include "Kernels.cuh"
#include "State/Reset.cuh"
#include "Cuda/PrefixSum.cuh"
#include "Physics/CarArena/BroadPhase.cuh"
#include "Physics/CarArena/SAT.cuh"
#include "Physics/CarArena/Clip.cuh"
#include "Physics/CarArena/Solve.cuh"
#include "Physics/BallArena/Solve.cuh"
#include "Physics/BoostPads.cuh"
#include "Physics/CarCar/Solve.cuh"
#include "Physics/Controls.cuh"
#include "Physics/FinishTick.cuh"
#include "Physics/SuspensionRaycast.cuh"

__global__ void resetKernel(GameState* __restrict__ state)
{
    int simIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (simIdx >= state->nSim) return;

    if (simIdx == 0) state->tickCount = 0;

    resetToKickoff(state, simIdx);
}

__global__ void resetDonesKernel(
    GameState* __restrict__ state,
    Workspace* __restrict__ space,
    int maxTicks,
    int overtimeTimeoutTicks,
    int noTouchTimeoutTicks,
    EventBuffer events)
{
    const int simIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (simIdx >= state->nSim) return;

    resetAfterDone(
        state, space, simIdx, 
        maxTicks, 
        overtimeTimeoutTicks,
        noTouchTimeoutTicks);

    if (state->episodeTicks[simIdx] == 0)
    {
        events.invalidate(simIdx);
    }
}

__global__ void resetSelectedKernel(
    GameState* __restrict__ state,
    Workspace* __restrict__ space,
    const bool* __restrict__ mask,
    EventBuffer events)
{
    const int simIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (simIdx >= state->nSim || !mask[simIdx]) return;

    resetEpisode(state, space, simIdx);
    events.invalidate(simIdx);
}

__global__ void beginStepKernel(
    GameState* __restrict__ state,
    Workspace* __restrict__ space)
{
    const int carIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (carIdx >= state->nTotalCars) return;

    if (carIdx == 0) state->tickCount++;
    
    if (carIdx % state->nCars == 0)
    {
        state->episodeTicks[carIdx / state->nCars]++;
    }
}

__global__ void carArenaBroadPhaseKernel(
    GameState* __restrict__ state,
    Workspace* __restrict__ space,
    ArenaMesh* __restrict__ arena,
    bool includeSleepingBalls)
{
    int carIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (carIdx >= state->nTotalCars) return;

    carArenaBroadPhase(state, space, arena, carIdx);

    if (carIdx < state->nSim)
    {
        ballArenaBroadPhase(state, space, arena, carIdx, includeSleepingBalls);
    }
}

__global__ void carControlsKernel(
    GameState* __restrict__ state,
    Workspace* __restrict__ space,
    const DiscreteControls* __restrict__ actions,
    EventBuffer events)
{
    const int carIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (carIdx >= state->nTotalCars) return;

    state->cars.controls[carIdx] = actions[carIdx].decode();
    processCarControls(state, space, carIdx, events);
}

__global__ void carContinuousControlsKernel(
    GameState* __restrict__ state,
    Workspace* __restrict__ space,
    const ContinuousControls* __restrict__ actions,
    EventBuffer events)
{
    const int carIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (carIdx >= state->nTotalCars) return;

    state->cars.controls[carIdx] = actions[carIdx].decode();
    processCarControls(state, space, carIdx, events);
}

__global__ void carArenaSATKernel(
    GameState* __restrict__ state,
    Workspace* __restrict__ space,
    ArenaMesh* __restrict__ arena)
{
    const int startIdx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int numPairs = __ldg(&space->bp.triPrefix[state->nTotalCars]);

    for (int i = startIdx; i < numPairs; i += stride)
    {
        const int2 found =
            binarySearchWithValue(space->bp.triPrefix, state->nTotalCars, i);
        const int carIdx = found.x;
        const int offset = i - found.y;

        writeCarTriPairResult(state, space, arena, carIdx, offset);
    }
}

__global__ void carDirectControlsKernel(
    GameState *__restrict__ state,
    Workspace *__restrict__ space,
    const CarControls *__restrict__ actions,
    EventBuffer events)
{
    const int carIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (carIdx >= state->nTotalCars) return;

    state->cars.controls[carIdx] = actions[carIdx];
    processCarControls(state, space, carIdx, events);
}

__global__ void carArenaClipKernel(
    ArenaMesh* __restrict__ arena,
    Workspace* __restrict__ space)
{
    const int start = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    for (int hitIdx = start; hitIdx < space->ctNrw.maxCarTriPairs; hitIdx += stride)
    {
        carArenaClip(arena, space, hitIdx);
    }
}

__global__ void carSuspensionTriKernel(
    GameState* __restrict__ state,
    Workspace* __restrict__ space,
    ArenaMesh* __restrict__ arena)
{
    const int startIdx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int numPairs = __ldg(&space->bp.triPrefix[state->nTotalCars]);

    for (int i = startIdx; i < numPairs; i += stride)
    {
        const int2 found =
            binarySearchWithValue(space->bp.triPrefix, state->nTotalCars, i);

        testArenaWheelPair(state, space, arena, found.x, i - found.y);
    }
}

__global__ void carSuspensionRaycastKernel(
    GameState* __restrict__ state,
    Workspace* __restrict__ space,
    ArenaMesh* __restrict__ arena)
{
    const int carIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (carIdx >= state->nTotalCars) return;

    finishCarSuspensionRaycast(state, space, arena, carIdx);
}

__global__ void carArenaSolveKernel(
    GameState* __restrict__ state,
    Workspace* __restrict__ space,
    ArenaMesh* __restrict__ arena,
    EventBuffer events)
{
    const int start = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    for (int carIdx = start; carIdx < state->nTotalCars; carIdx += stride)
    {
        solveCarArena(state, space, arena, carIdx, events);
    }
}

__global__ void carCarSolveKernel(
    GameState* __restrict__ state,
    Workspace* __restrict__ space,
    EventBuffer events)
{
    const int simIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (simIdx >= state->nSim) return;

    solveCarCarForSim(state, space, simIdx, events);
}

__global__ void ballArenaContactKernel(
    GameState* __restrict__ state,
    Workspace* __restrict__ space,
    ArenaMesh* __restrict__ arena)
{
    const int nTotalCars = state->nTotalCars;
    const int nSim = state->nSim;
    const int base = __ldg(&space->bp.triPrefix[nTotalCars]);
    const int numPairs = __ldg(&space->bp.triPrefix[nTotalCars + nSim]) - base;
    const int startIdx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    for (int i = startIdx; i < numPairs; i += stride)
    {
        const int2 found = binarySearchWithValue(
            space->bp.triPrefix + nTotalCars, nSim, base + i);
        const int simIdx = found.x;
        const int offset = (base + i) - found.y;
        const int triIdx = __ldg(
            &arena->ballTriIdx[space->ballHit.cellStart[simIdx] + offset]);

        BallArenaContact contact;
        if (sphereTriangleContact(
            contact, state->ball.pos[simIdx], BALL_COLLISION_RADIUS, arena->ldg(triIdx)))
        {
            const int slot = atomicAdd(&space->ballHit.hitCount[simIdx], 1);
            if (slot < MAX_BALL_ARENA_HITS)
            {
                space->ballHit.hitTris[simIdx * MAX_BALL_ARENA_HITS + slot] = triIdx;
            }
        }
    }
}

__global__ void ballSolveKernel(
    GameState* __restrict__ state,
    Workspace* __restrict__ space,
    ArenaMesh* __restrict__ arena,
    EventBuffer events)
{
    const int simIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (simIdx >= state->nSim) return;

    solveBallForSimImpl<false>(state, arena, simIdx, events.touches, events, space);
}

__global__ void ballSolveNativeKernel(
    GameState* __restrict__ state,
    ArenaMesh* __restrict__ arena,
    EventBuffer events)
{
    const int simIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (simIdx >= state->nSim) return;

    solveBallForSimImpl<true>(state, arena, simIdx, events.touches, events);
}

__global__ void integrateCarsKernel(GameState* __restrict__ state)
{
    const int carIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (carIdx >= state->nTotalCars) return;

    integrateCar(state, carIdx);
}

__global__ void applyImpulseCacheKernel(
    GameState* __restrict__ state,
    EventBuffer events)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < state->nSim) finishBallTick(state, idx, events);
    if (idx >= state->nTotalCars) return;

    finishCarTick(state, idx);
}

__global__ void boostPadKernel(GameState* __restrict__ state)
{
    const int start = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int slotCount = state->nSim * NUM_BOOST_PADS;

    for (int slotIdx = start; slotIdx < slotCount; slotIdx += stride)
    {
        processBoostPad(state, slotIdx);
    }
}
