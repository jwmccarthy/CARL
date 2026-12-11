#include "RLEnvironment.cuh"

#include <cstdlib>

#ifdef CARL_USE_HIP
#include <hipcub/hipcub.hpp>
using DeviceScan = hipcub::DeviceScan;
#else
#include <cuda_runtime_api.h>
#include <cub/device/device_scan.cuh>
using DeviceScan = cub::DeviceScan;
#endif

#include "Kernels.cuh"
#include "Cuda/Profiler.cuh"
#include "Cuda/DeviceArray.cuh"

PrefixSum::PrefixSum(int *input, int *output, int count)
    : count(count), input(input), output(output)
{
    CUDA_CHECK(DeviceScan::ExclusiveSum(nullptr, bytes, input, output, count));
    CUDA_CHECK(cudaMalloc(&buffer, bytes));
}

PrefixSum::~PrefixSum()
{
    CUDA_CHECK(cudaFree(buffer));
}

void PrefixSum::scan()
{
    CUDA_CHECK(DeviceScan::ExclusiveSum(buffer, bytes, input, output, count));
}

void PrefixSum::scanOnStream(cudaStream_t stream)
{
    CUDA_CHECK(DeviceScan::ExclusiveSum(buffer, bytes, input, output, count, stream));
}

RLEnvironment::RLEnvironment(
    const int nSim,
    const int nBlue,
    const int nOrange,
    const int seed)
    : h_state(nSim, nBlue, nOrange, seed)
    , h_space(nSim, h_state.nCars, h_state.nTotalCars)
    , carTriCandPrefix(
        h_space.bp.numTris,
        h_space.bp.triPrefix,
        h_state.nTotalCars + h_state.nSim + 1)
{
    cudaMallocCopy(d_state, h_state);
    cudaMallocCopy(d_space, h_space);
    cudaMallocCopy(d_arena, h_arena);

    CUDA_CHECK(cudaStreamCreate(&stream));

    threadPerSimKernelConfig
        .setBlockDim(32)
        .setGridFromThreads(nSim)
        .setStream(stream);

    threadPerCarKernelConfig
        .setBlockDim(128)
        .setGridFromThreads(h_state.nTotalCars)
        .setStream(stream);

    carTriPairKernelConfig
        .setBlockDim(128)
        .setGridFromSMs(8)
        .setStream(stream);

    solveKernelConfig
        .setBlockDim(64)
        .setGridFromThreads(h_state.nTotalCars)
        .setStream(stream);

    boostPadKernelConfig
        .setBlockDim(128)
        .setGridFromThreads(nSim * NUM_BOOST_PADS)
        .setStream(stream);
}

RLEnvironment::~RLEnvironment()
{
    CUDA_CHECK(cudaFree(d_state));
    CUDA_CHECK(cudaFree(d_space));
    CUDA_CHECK(cudaFree(d_arena));

    CUDA_CHECK(cudaStreamDestroy(stream));
}

void RLEnvironment::beginStep()
{
    threadPerCarKernelConfig.launch(
        beginStepKernel, d_state, d_space);
}

void RLEnvironment::stepBroadSusp(bool includeSleepingBalls)
{
    threadPerCarKernelConfig.launch(
        carArenaBroadPhaseKernel, d_state, d_space, d_arena, includeSleepingBalls);

    carTriCandPrefix.scanOnStream(stream);

    carTriPairKernelConfig.launch(
        carSuspensionTriKernel, d_state, d_space, d_arena);

    threadPerCarKernelConfig.launch(
        carSuspensionRaycastKernel, d_state, d_space, d_arena);
}

void RLEnvironment::stepControls(const DiscreteControls* actions, EventBuffer events)
{
    threadPerCarKernelConfig.launch(
        carControlsKernel, d_state, d_space, actions, events);
}

void RLEnvironment::stepControls(const ContinuousControls* actions, EventBuffer events)
{
    threadPerCarKernelConfig.launch(
        carContinuousControlsKernel, d_state, d_space, actions, events);
}

void RLEnvironment::stepControls(const CarControls *actions, EventBuffer events)
{
    threadPerCarKernelConfig.launch(carDirectControlsKernel, d_state, d_space, actions, events);
}

void RLEnvironment::stepNarrow()
{
    carTriPairKernelConfig.launch(
        carArenaSATKernel, d_state, d_space, d_arena);

    carTriPairKernelConfig.launch(
        carArenaClipKernel, d_arena, d_space);
}

void RLEnvironment::stepCarManifoldSolve(EventBuffer events)
{
    solveKernelConfig.launch(
        carArenaSolveKernel, d_state, d_space, d_arena, events);
}

void RLEnvironment::stepCarCarSolve(EventBuffer events)
{
    threadPerSimKernelConfig.launch(
        carCarSolveKernel, d_state, d_space, events);

    if (h_arena.hasNativeMetadata)
    {
        threadPerSimKernelConfig.launch(
            ballSolveNativeKernel, d_state, d_arena, events);
    }
    else
    {
        carTriPairKernelConfig.launch(
            ballArenaContactKernel, d_state, d_space, d_arena);

        threadPerSimKernelConfig.launch(
            ballSolveKernel, d_state, d_space, d_arena, events);
    }
}

void RLEnvironment::integrateCars()
{
    threadPerCarKernelConfig.launch(
        integrateCarsKernel, d_state);
}

void RLEnvironment::applyImpulseCache(EventBuffer events)
{
    threadPerCarKernelConfig.launch(
        applyImpulseCacheKernel, d_state, events);
}

void RLEnvironment::stepBoostPad()
{
    boostPadKernelConfig.launch(
        boostPadKernel, d_state);
}

void RLEnvironment::step(const DiscreteControls* actions, EventBuffer events)
{
    PROFILE("init step",      beginStep());
    PROFILE("broad+susp",     stepBroadSusp(events.enabled()));
    PROFILE("controls",       stepControls(actions, events));
    PROFILE("narrow",         stepNarrow());
    PROFILE("manifold+solve", stepCarManifoldSolve(events));
    PROFILE("car-car+ball",   stepCarCarSolve(events));
    PROFILE("integrate-cars", integrateCars());
    PROFILE("impulse-cache",  applyImpulseCache(events));
    PROFILE("boost-pads",     stepBoostPad());
}

void RLEnvironment::step(
    const ContinuousControls* actions, EventBuffer events)
{
    PROFILE("init step",      beginStep());
    PROFILE("broad+susp",     stepBroadSusp(events.enabled()));
    PROFILE("controls",       stepControls(actions, events));
    PROFILE("narrow",         stepNarrow());
    PROFILE("manifold+solve", stepCarManifoldSolve(events));
    PROFILE("car-car+ball",   stepCarCarSolve(events));
    PROFILE("integrate-cars", integrateCars());
    PROFILE("impulse-cache",  applyImpulseCache(events));
    PROFILE("boost-pads",     stepBoostPad());
}

void RLEnvironment::reset()
{
    h_state.reset();
    h_space.reset();

    PROFILE("reset", threadPerSimKernelConfig.launch(resetKernel, d_state));
}

void RLEnvironment::step(const CarControls *actions, EventBuffer events)
{
    PROFILE("init step", beginStep());
    PROFILE("broad+susp", stepBroadSusp(events.enabled()));
    PROFILE("controls", stepControls(actions, events));
    PROFILE("narrow", stepNarrow());
    PROFILE("manifold+solve", stepCarManifoldSolve(events));
    PROFILE("car-car+ball", stepCarCarSolve(events));
    PROFILE("integrate-cars", integrateCars());
    PROFILE("impulse-cache", applyImpulseCache(events));
    PROFILE("boost-pads", stepBoostPad());
}

void RLEnvironment::resetDones(
    int maxTicks,
    int overtimeTimeoutTicks,
    int noTouchTimeoutTicks,
    EventBuffer events)
{
    PROFILE("reset dones", threadPerSimKernelConfig.launch(
        resetDonesKernel, d_state, d_space,
        maxTicks, overtimeTimeoutTicks, noTouchTimeoutTicks, events));
}

void RLEnvironment::resetSelected(const bool* mask, EventBuffer events)
{
    PROFILE("reset selected", threadPerSimKernelConfig.launch(
        resetSelectedKernel, d_state, d_space, mask, events));
}
