#pragma once

#include "State/Events.cuh"
#include "State/GameState.cuh"
#include "State/Workspace.cuh"
#include "Arena/ArenaMesh.cuh"

__global__ void resetKernel(GameState* __restrict__ state);

__global__ void resetSelectedKernel(
    GameState* __restrict__ state,
    Workspace* __restrict__ space,
    const bool* __restrict__ mask,
    EventBuffer events);

__global__ void resetDonesKernel(
    GameState* __restrict__ state,
    Workspace* __restrict__ space,
    int maxTicks,
    int overtimeTimeoutTicks,
    int noTouchTimeoutTicks,
    EventBuffer events);

__global__ void beginStepKernel(
    GameState* __restrict__ state,
    Workspace* __restrict__ space);

__global__ void carControlsKernel(
    GameState* __restrict__ state,
    Workspace* __restrict__ space,
    const DiscreteControls* __restrict__ actions,
    EventBuffer events);

__global__ void carContinuousControlsKernel(
    GameState* __restrict__ state,
    Workspace* __restrict__ space,
    const ContinuousControls* __restrict__ actions,
    EventBuffer events);

__global__ void carDirectControlsKernel(
    GameState *__restrict__ state,
    Workspace *__restrict__ space,
    const CarControls *__restrict__ actions,
    EventBuffer events);

__global__ void carArenaBroadPhaseKernel(
    GameState* __restrict__ state,
    Workspace* __restrict__ space,
    ArenaMesh* __restrict__ arena,
    bool includeSleepingBalls = false);

__global__ void carSuspensionTriKernel(
    GameState* __restrict__ state,
    Workspace* __restrict__ space,
    ArenaMesh* __restrict__ arena);

__global__ void carSuspensionRaycastKernel(
    GameState* __restrict__ state,
    Workspace* __restrict__ space,
    ArenaMesh* __restrict__ arena);

__global__ void carArenaSATKernel(
    GameState* __restrict__ state,
    Workspace* __restrict__ space,
    ArenaMesh* __restrict__ arena);

__global__ void carArenaClipKernel(
    ArenaMesh* __restrict__ arena,
    Workspace* __restrict__ space);

__global__ void carArenaSolveKernel(
    GameState* __restrict__ state,
    Workspace* __restrict__ space,
    ArenaMesh* __restrict__ arena,
    EventBuffer events);

__global__ void carCarSolveKernel(
    GameState* __restrict__ state,
    Workspace* __restrict__ space,
    EventBuffer events);

__global__ void ballArenaContactKernel(
    GameState* __restrict__ state,
    Workspace* __restrict__ space,
    ArenaMesh* __restrict__ arena);

__global__ void ballSolveKernel(
    GameState* __restrict__ state,
    Workspace* __restrict__ space,
    ArenaMesh* __restrict__ arena,
    EventBuffer events);

__global__ void ballSolveNativeKernel(
    GameState* __restrict__ state,
    ArenaMesh* __restrict__ arena,
    EventBuffer events);

__global__ void integrateCarsKernel(GameState* __restrict__ state);

__global__ void applyImpulseCacheKernel(
    GameState* __restrict__ state,
    EventBuffer events);

__global__ void boostPadKernel(GameState* __restrict__ state);
