#include <cstdint>
#include <cstring>
#include <deque>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <pybind11/pybind11.h>

#include "RLEnvironment.cuh"
#include "EnvIO.cuh"
#include "Physics/BoostPads.cuh"

namespace py = pybind11;

// Accept a DLPack capsule or order a producer onto CARL's CUDA stream.
static py::capsule toCapsule(py::object obj, cudaStream_t stream)
{
    if (py::isinstance<py::capsule>(obj))
    {
        return obj.cast<py::capsule>();
    }

    if (stream)
    {
        return obj.attr("__dlpack__")(
            py::arg("stream") = reinterpret_cast<intptr_t>(stream)
        ).cast<py::capsule>();
    }

    return obj.attr("__dlpack__")().cast<py::capsule>();
}

// Only delete if still named "dltensor" - consumers rename to prevent double-free
static void capsuleDeleter(PyObject* o)
{
    const char* name = PyCapsule_GetName(o);
    if (name && std::strcmp(name, "dltensor") == 0)
    {
        auto* t = static_cast<DLManagedTensor*>(
            PyCapsule_GetPointer(o, "dltensor"));

        if (t)
        {
            if (t->deleter) t->deleter(t);
            else delete t;
        }
    }
}

// Wrap DLManagedTensor in a capsule, deleter frees wrapper not EnvIO's buffer
static py::object tensorToCapsule(DLManagedTensor* tensor)
{
    tensor->deleter = [](DLManagedTensor* self) { delete self; };
    return py::capsule(tensor, "dltensor", capsuleDeleter);
}

template<typename T>
static py::object eventTensor(
    const DeviceArray<T>& array,
    int64_t* shape,
    int ndim)
{
    if (!array.ptr)
    {
        throw py::value_error("requested event capture is disabled");
    }

    if constexpr (std::is_same_v<T, float>)
    {
        return tensorToCapsule(makeFloatTensor(array.ptr, shape, ndim));
    }
    else
    {
        return tensorToCapsule(makeIntTensor(array.ptr, shape, ndim));
    }
}

struct TensorView
{
    py::capsule capsule;
    DLTensor tensor;
};

// DLPack owners are released on the Python thread after native reads complete.
struct PendingReset
{
    std::vector<py::object> inputs;
    cudaEvent_t complete = nullptr;
};

// Holds env + I/O, DLPack tensors to Python are non-owning views over EnvIO buffers
class EnvWrapper
{
    RLEnvironment env;
    EnvIO io;
    int frameskip;
    bool packState;
    bool transitionObsDoneOnly;
    std::deque<PendingReset> pendingResets;
    std::vector<cudaEvent_t> eventPool;
#ifndef CARL_USE_HIP
    cudaGraphExec_t stepGraphExec = nullptr;
    cudaGraphExec_t continuousStepGraphExec = nullptr;
#endif

    cudaEvent_t acquireEvent()
    {
        if (!eventPool.empty())
        {
            cudaEvent_t event = eventPool.back();
            eventPool.pop_back();
            return event;
        }

        cudaEvent_t event = nullptr;
        CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        return event;
    }

    void destroyStepGraphs()
    {
#ifndef CARL_USE_HIP
        if (stepGraphExec)
        {
            CUDA_CHECK(cudaGraphExecDestroy(stepGraphExec));
            stepGraphExec = nullptr;
        }
        if (continuousStepGraphExec)
        {
            CUDA_CHECK(cudaGraphExecDestroy(continuousStepGraphExec));
            continuousStepGraphExec = nullptr;
        }
#endif
    }

    void runStepBody(bool continuous)
    {
        io.events.clearBuffers();

        for (int tick = 0; tick < frameskip; tick++)
        {
            if (continuous)
            {
                env.step(io.getContinuousActions(), io.events.tickBuffer(tick));
            }
            else
            {
                env.step(io.getActions(), io.events.tickBuffer(tick));
            }
        }

        io.packRewardsDones(env.getDeviceState(), frameskip);
        if (packState) io.packTransitionState(env.getDeviceState(), frameskip);
        io.packTransitionObs(
            env.getDeviceState(),
            transitionObsDoneOnly ? io.getDones() : nullptr);
        env.resetDones(
            io.getMaxTicks(), io.getOvertimeTimeoutTicks(),
            io.getNoTouchTimeoutTicks(), io.events.buffer());
        io.packRawMatchState(env.getDeviceState());
        io.packObs(env.getDeviceState());
        if (packState) io.packState(env.getDeviceState());
    }

    void launchStepBody(bool continuous)
    {
        io.events.waitForConsumers();

#ifndef CARL_USE_HIP
        cudaGraphExec_t& graphExec = continuous
            ? continuousStepGraphExec
            : stepGraphExec;

        if (!graphExec)
        {
            cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(env.getStream(), &status) == cudaSuccess
                && status == cudaStreamCaptureStatusNone)
            {
                const cudaError_t err = cudaStreamBeginCapture(
                    env.getStream(), cudaStreamCaptureModeRelaxed);
                if (err == cudaSuccess)
                {
                    runStepBody(continuous);
                    cudaGraph_t graph = nullptr;
                    CUDA_CHECK(cudaStreamEndCapture(env.getStream(), &graph));
                    CUDA_CHECK(cudaGraphInstantiateWithFlags(&graphExec, graph, 0));
                    CUDA_CHECK(cudaGraphDestroy(graph));
                }
            }
        }

        if (graphExec)
        {
            CUDA_CHECK(cudaGraphLaunch(graphExec, env.getStream()));
            return;
        }
#endif

        runStepBody(continuous);
    }

    void releaseResetInputs()
    {
        while (!pendingResets.empty())
        {
            const cudaError_t status = cudaEventQuery(pendingResets.front().complete);
            if (status == cudaErrorNotReady) return;

            CUDA_CHECK(status);
            eventPool.push_back(pendingResets.front().complete);
            pendingResets.pop_front();
        }
    }

    void retainInputs(std::vector<py::capsule> capsules)
    {
        releaseResetInputs();
        std::vector<py::object> inputs(capsules.begin(), capsules.end());
        cudaEvent_t complete = acquireEvent();
        pendingResets.push_back({ std::move(inputs), complete });
        CUDA_CHECK(cudaEventRecord(complete, env.getStream()));
    }

    const int32_t* actionData(const DLManagedTensor* tensor) const
    {
        if (!tensor) throw py::value_error("invalid DLPack tensor");

        const DLTensor& t = tensor->dl_tensor;
        const bool validType = t.dtype.code == kDLInt
            && t.dtype.bits == 32 && t.dtype.lanes == 1;

        if (!validType)
        {
            throw py::type_error("actions must have dtype int32");
        }

        if (t.device.device_type != CARL_DL_DEVICE || t.device.device_id != 0)
        {
            throw py::value_error("actions must be on cuda:0");
        }

        bool dimMismatch = t.ndim != 3
                        || t.shape[0] != env.getNSim()
                        || t.shape[1] != env.getNCars()
                        || t.shape[2] != ACT_PER_CAR;

        if (dimMismatch)
        {
            throw py::value_error("actions must have shape [n_sim, n_cars, 7]");
        }

        bool strideMismatch = t.strides && (
               t.strides[2] != 1
            || t.strides[1] != ACT_PER_CAR
            || t.strides[0] != env.getNCars() * ACT_PER_CAR
        );

        if (strideMismatch)
        {
            throw py::value_error("actions must be contiguous");
        }

        return reinterpret_cast<const int32_t*>(
            static_cast<const char*>(t.data) + t.byte_offset);
    }

    const float* continuousActionData(const DLManagedTensor* tensor) const
    {
        if (!tensor) throw py::value_error("invalid DLPack tensor");

        const DLTensor& t = tensor->dl_tensor;
        const bool validType = t.dtype.code == kDLFloat
            && t.dtype.bits == 32 && t.dtype.lanes == 1;
        if (!validType)
        {
            throw py::type_error("continuous actions must have dtype float32");
        }
        if (t.device.device_type != CARL_DL_DEVICE || t.device.device_id != 0)
        {
            throw py::value_error("continuous actions must be on cuda:0");
        }
        const bool dimMismatch = t.ndim != 3
            || t.shape[0] != env.getNSim()
            || t.shape[1] != env.getNCars()
            || t.shape[2] != ACT_PER_CAR;
        if (dimMismatch)
        {
            throw py::value_error(
                "continuous actions must have shape [n_sim, n_cars, 7]");
        }
        const bool strideMismatch = t.strides && (
               t.strides[2] != 1
            || t.strides[1] != ACT_PER_CAR
            || t.strides[0] != env.getNCars() * ACT_PER_CAR
        );
        if (strideMismatch)
        {
            throw py::value_error("continuous actions must be contiguous");
        }

        return reinterpret_cast<const float*>(
            static_cast<const char*>(t.data) + t.byte_offset);
    }

    void validateTensor(
        const DLTensor& tensor,
        const char* name,
        std::initializer_list<int64_t> shape,
        uint8_t type,
        uint8_t bits) const
    {
        if (tensor.dtype.code != type
            || tensor.dtype.bits != bits
            || tensor.dtype.lanes != 1)
        {
            throw py::type_error(std::string(name) + " has an invalid dtype");
        }

        if (tensor.device.device_type != CARL_DL_DEVICE || tensor.device.device_id != 0)
        {
            throw py::value_error(std::string(name) + " must be on cuda:0");
        }

        if (tensor.ndim != static_cast<int32_t>(shape.size()))
        {
            throw py::value_error(std::string(name) + " has an invalid shape");
        }

        int dim = 0;
        int64_t stride = 1;
        for (int64_t expected : shape)
        {
            if (tensor.shape[dim++] != expected)
            {
                throw py::value_error(std::string(name) + " has an invalid shape");
            }
        }
        if (tensor.strides)
        {
            for (int i = tensor.ndim - 1; i >= 0; i--)
            {
                // Size-one dimensions may carry any stride while remaining
                // contiguous because they address only one element.
                if (tensor.shape[i] > 1 && tensor.strides[i] != stride)
                {
                    throw py::value_error(std::string(name) + " must be contiguous");
                }
                stride *= tensor.shape[i];
            }
        }
    }

    TensorView tensorData(
        py::object obj,
        const char* name,
        std::initializer_list<int64_t> shape,
        uint8_t type,
        uint8_t bits,
        bool orderStream = true) const
    {
        py::capsule capsule = toCapsule(obj, orderStream ? env.getStream() : nullptr);
        const DLManagedTensor* managed = capsule.get_pointer<DLManagedTensor>();
        if (!managed) throw py::value_error("invalid DLPack tensor");

        const DLTensor tensor = managed->dl_tensor;
        validateTensor(tensor, name, shape, type, bits);
        return { std::move(capsule), tensor };
    }

    TensorView selectionData(py::object obj, int& nSelected) const
    {
        py::capsule capsule = toCapsule(obj, env.getStream());
        const DLManagedTensor* managed = capsule.get_pointer<DLManagedTensor>();
        if (!managed) throw py::value_error("invalid DLPack tensor");

        const DLTensor tensor = managed->dl_tensor;
        const bool validType = tensor.dtype.code == kDLInt
            && tensor.dtype.bits == 64 && tensor.dtype.lanes == 1;
        if (!validType)
        {
            throw py::type_error("simulation_indices must have dtype int64");
        }
        if (tensor.device.device_type != CARL_DL_DEVICE || tensor.device.device_id != 0)
        {
            throw py::value_error("simulation_indices must be on cuda:0");
        }
        if (tensor.ndim != 1)
        {
            throw py::value_error("simulation_indices must be one-dimensional");
        }
        if (tensor.strides && tensor.strides[0] != 1)
        {
            throw py::value_error("simulation_indices must be contiguous");
        }
        if (tensor.shape[0] > env.getNSim())
        {
            throw py::value_error("too many simulation_indices");
        }

        nSelected = static_cast<int>(tensor.shape[0]);
        return { std::move(capsule), tensor };
    }

    static const void* data(const DLTensor& tensor)
    {
        return static_cast<const char*>(tensor.data) + tensor.byte_offset;
    }

public:
    EnvWrapper(
        int nSim,
        int nBlue,
        int nOrange,
        int seed,
        int frameskip,
        bool invertOrange,
        bool normalize,
        bool previousControls,
        bool captureBallTouches,
        bool captureEvents,
        bool boostPadTimers,
        bool packState,
        bool transitionObsDoneOnly)
        : env(nSim, nBlue, nOrange, seed)
        , io(nSim, env.getNCars(), env.getStream(), invertOrange, normalize,
             previousControls, frameskip, captureBallTouches, captureEvents,
             boostPadTimers)
        , frameskip(frameskip)
        , packState(packState)
        , transitionObsDoneOnly(transitionObsDoneOnly)
    {
        if (frameskip < 1)
        {
            throw py::value_error("frameskip must be at least 1");
        }

        env.reset();
        io.packObs(env.getDeviceState());
        if (packState)
        {
            io.packState(env.getDeviceState());
            io.packTransitionState(env.getDeviceState(), 1);
        }
        io.packRewardsDones(env.getDeviceState(), 1);
        io.packRawMatchState(env.getDeviceState());
    }

    ~EnvWrapper()
    {
        destroyStepGraphs();

        if (!pendingResets.empty())
        {
            CUDA_CHECK(cudaStreamSynchronize(env.getStream()));
            for (auto& pending : pendingResets)
            {
                CUDA_CHECK(cudaEventDestroy(pending.complete));
            }
            pendingResets.clear();
        }

        for (cudaEvent_t event : eventPool)
        {
            CUDA_CHECK(cudaEventDestroy(event));
        }
        eventPool.clear();
    }

    py::object step(py::object actions)
    {
        releaseResetInputs();

        py::capsule capsule = toCapsule(actions, env.getStream());
        const DLManagedTensor* actTensor = capsule.get_pointer<DLManagedTensor>();
        io.setActions(actionData(actTensor));
        launchStepBody(false);

        return tensorToCapsule(io.getObsTensor());
    }

    py::object stepContinuous(py::object actions)
    {
        releaseResetInputs();

        py::capsule capsule = toCapsule(actions, env.getStream());
        const DLManagedTensor* actTensor = capsule.get_pointer<DLManagedTensor>();
        io.setContinuousActions(continuousActionData(actTensor));
        launchStepBody(true);

        return tensorToCapsule(io.getObsTensor());
    }

    void reset()
    {
        releaseResetInputs();

        env.reset();
        io.events.reset();
        io.packObs(env.getDeviceState());
        if (packState)
        {
            io.packState(env.getDeviceState());
            io.packTransitionState(env.getDeviceState(), 1);
        }
        io.packRewardsDones(env.getDeviceState(), 1);
        io.packRawMatchState(env.getDeviceState());
    }

    void resetSelected(py::object mask)
    {
        const auto selected = tensorData(mask, "mask", {env.getNSim()}, kDLBool, 8);
        env.resetSelected(static_cast<const bool*>(data(selected.tensor)), io.events.buffer());
        io.packRawMatchState(env.getDeviceState());
        io.packObs(env.getDeviceState());
        if (packState) io.packState(env.getDeviceState());
        retainInputs({selected.capsule});
    }


    void setBall(
        py::object position,
        py::object velocity,
        py::object angularVelocity,
        py::object simulationIndices)
    {
        int nSelected = env.getNSim();
        std::optional<TensorView> selection;
        const int64_t* selected = nullptr;
        if (!simulationIndices.is_none())
        {
            selection.emplace(selectionData(simulationIndices, nSelected));
            selected = static_cast<const int64_t*>(data(selection->tensor));
            nSelected = static_cast<int>(selection->tensor.shape[0]);
        }

        const auto pos = tensorData(
            position, "position", { nSelected, 3 }, kDLFloat, 32);

        const auto vel = tensorData(
            velocity, "velocity", { nSelected, 3 }, kDLFloat, 32);

        const auto ang = tensorData(
            angularVelocity, "angular_velocity", { nSelected, 3 }, kDLFloat, 32);

        io.setBall(env.getDeviceState(),
            static_cast<const float*>(data(pos.tensor)),
            static_cast<const float*>(data(vel.tensor)),
            static_cast<const float*>(data(ang.tensor)),
            selected, nSelected);

        io.packObs(env.getDeviceState());
        io.packState(env.getDeviceState());
        io.packTransitionState(env.getDeviceState(), 1);
        std::vector<py::capsule> inputs = {pos.capsule, vel.capsule, ang.capsule};
        if (selection) inputs.push_back(selection->capsule);
        retainInputs(std::move(inputs));
    }

    void setCar(
        py::object position,
        py::object rotation,
        py::object velocity,
        py::object angularVelocity,
        py::object demoed,
        py::object boost,
        py::object internalState,
        py::object simulationIndices)
    {
        int nSelected = env.getNSim();
        std::optional<TensorView> selection;
        const int64_t* selected = nullptr;
        if (!simulationIndices.is_none())
        {
            selection.emplace(selectionData(simulationIndices, nSelected));
            selected = static_cast<const int64_t*>(data(selection->tensor));
            nSelected = static_cast<int>(selection->tensor.shape[0]);
        }

        const std::initializer_list<int64_t> vecShape = {
            nSelected, env.getNCars(), 3
        };

        const auto pos = tensorData(position, "position",
            vecShape, kDLFloat, 32);

        const auto rot = tensorData(rotation, "rotation",
            { nSelected, env.getNCars(), 4 }, kDLFloat, 32);

        const auto vel = tensorData(velocity, "velocity",
            vecShape, kDLFloat, 32);

        const auto ang = tensorData(angularVelocity, "angular_velocity",
            vecShape, kDLFloat, 32);

        py::capsule demoCapsule = toCapsule(demoed, env.getStream());
        const DLManagedTensor* demoTensor = demoCapsule.get_pointer<DLManagedTensor>();

        if (!demoTensor)
        {
            throw py::value_error("invalid DLPack tensor");
        }

        const DLTensor demo = demoTensor->dl_tensor;
        const bool byteDemoed = demo.dtype.code == kDLBool && demo.dtype.bits == 8;

        if (!byteDemoed && !(demo.dtype.code == kDLInt && demo.dtype.bits == 32))
        {
            throw py::type_error("demoed must have dtype bool or int32");
        }

        validateTensor(demo, "demoed",
            { nSelected, env.getNCars() }, demo.dtype.code, demo.dtype.bits);

        const float* boostData = nullptr;
        std::optional<TensorView> boostTensor;
        if (!boost.is_none())
        {
            boostTensor.emplace(tensorData(boost, "boost",
                { nSelected, env.getNCars() }, kDLFloat, 32));
            boostData = static_cast<const float*>(data(boostTensor->tensor));
        }

        const float* internalData = nullptr;
        std::optional<TensorView> internalTensor;
        if (!internalState.is_none())
        {
            internalTensor.emplace(tensorData(internalState, "internal_state",
                { nSelected, env.getNCars(), CAR_INTERNAL_SIZE }, kDLFloat, 32));
            internalData = static_cast<const float*>(data(internalTensor->tensor));
        }

        io.setCar(env.getDeviceState(), env.getDeviceWorkspace(), env.getDeviceArena(),
            static_cast<const float*>(data(pos.tensor)),
            static_cast<const float*>(data(rot.tensor)),
            static_cast<const float*>(data(vel.tensor)),
            static_cast<const float*>(data(ang.tensor)),
            data(demo), byteDemoed, boostData, internalData, selected, nSelected);

        io.packObs(env.getDeviceState());
        io.packState(env.getDeviceState());
        io.packTransitionState(env.getDeviceState(), 1);
        std::vector<py::capsule> inputs = {
            pos.capsule, rot.capsule, vel.capsule, ang.capsule, demoCapsule
        };
        if (selection) inputs.push_back(selection->capsule);
        if (boostTensor) inputs.push_back(boostTensor->capsule);
        if (internalTensor) inputs.push_back(internalTensor->capsule);
        retainInputs(std::move(inputs));
    }

    void applyResetState(
        py::object ballPosition,
        py::object ballVelocity,
        py::object ballAngularVelocity,
        py::object carPosition,
        py::object carRotation,
        py::object carVelocity,
        py::object carAngularVelocity,
        py::object carDemoed,
        py::object carBoost,
        py::object carInternalState,
        py::object blueScore,
        py::object orangeScore,
        py::object episodeTicks,
        py::object simulationIndices,
        py::object resetMask,
        py::object sourceIndices)
    {
        releaseResetInputs();

        if (!resetMask.is_none() && !simulationIndices.is_none())
        {
            throw py::value_error("specify reset_mask or simulation_indices, not both");
        }

        bool ordered = false;
        const auto nextOrder = [&]() {
            const bool need = !ordered;
            ordered = true;
            return need;
        };

        int nSelected = env.getNSim();
        std::optional<TensorView> selection;
        const int64_t* selected = nullptr;
        if (!simulationIndices.is_none())
        {
            selection.emplace(selectionData(simulationIndices, nSelected));
            selected = static_cast<const int64_t*>(data(selection->tensor));
            ordered = true;
        }

        const bool* mask = nullptr;
        std::optional<TensorView> maskTensor;
        if (!resetMask.is_none())
        {
            maskTensor.emplace(tensorData(resetMask, "reset_mask",
                { env.getNSim() }, kDLBool, 8, nextOrder()));
            mask = static_cast<const bool*>(data(maskTensor->tensor));
        }

        const int64_t* source = nullptr;
        std::optional<TensorView> sourceTensor;
        int64_t bankSize = nSelected;

        py::capsule ballPosCapsule = toCapsule(
            ballPosition, nextOrder() ? env.getStream() : nullptr);
        const DLManagedTensor* ballPosManaged = ballPosCapsule.get_pointer<DLManagedTensor>();
        if (!ballPosManaged) throw py::value_error("invalid DLPack tensor");
        const DLTensor ballPosTensor = ballPosManaged->dl_tensor;

        if (!sourceIndices.is_none())
        {
            sourceTensor.emplace(tensorData(sourceIndices, "source_indices",
                { nSelected }, kDLInt, 64, false));
            source = static_cast<const int64_t*>(data(sourceTensor->tensor));

            if (ballPosTensor.ndim != 2 || ballPosTensor.shape[0] < 1)
            {
                throw py::value_error("ball_position has an invalid shape");
            }
            bankSize = ballPosTensor.shape[0];
        }

        // Validate every input before submitting any state-changing kernels.
        validateTensor(ballPosTensor, "ball_position",
            { bankSize, 3 }, kDLFloat, 32);
        const TensorView ballPos = { std::move(ballPosCapsule), ballPosTensor };
        const auto ballVel = tensorData(ballVelocity, "ball_velocity",
            { bankSize, 3 }, kDLFloat, 32, false);
        const auto ballAng = tensorData(ballAngularVelocity, "ball_angular_velocity",
            { bankSize, 3 }, kDLFloat, 32, false);
        const std::initializer_list<int64_t> vecShape = {
            bankSize, env.getNCars(), 3
        };
        const auto carPos = tensorData(carPosition, "car_position",
            vecShape, kDLFloat, 32, false);
        const auto carRot = tensorData(carRotation, "car_rotation",
            { bankSize, env.getNCars(), 4 }, kDLFloat, 32, false);
        const auto carVel = tensorData(carVelocity, "car_velocity",
            vecShape, kDLFloat, 32, false);
        const auto carAng = tensorData(carAngularVelocity, "car_angular_velocity",
            vecShape, kDLFloat, 32, false);

        py::capsule demoCapsule = toCapsule(carDemoed, nullptr);
        const DLManagedTensor* demoTensor = demoCapsule.get_pointer<DLManagedTensor>();
        if (!demoTensor) throw py::value_error("invalid DLPack tensor");
        const DLTensor demo = demoTensor->dl_tensor;
        const bool byteDemoed = demo.dtype.code == kDLBool && demo.dtype.bits == 8;
        if (!byteDemoed && !(demo.dtype.code == kDLInt && demo.dtype.bits == 32))
        {
            throw py::type_error("car_demoed must have dtype bool or int32");
        }
        validateTensor(demo, "car_demoed",
            { bankSize, env.getNCars() }, demo.dtype.code, demo.dtype.bits);

        const float* boostData = nullptr;
        std::optional<TensorView> boostTensor;
        if (!carBoost.is_none())
        {
            boostTensor.emplace(tensorData(carBoost, "car_boost",
                { bankSize, env.getNCars() }, kDLFloat, 32, false));
            boostData = static_cast<const float*>(data(boostTensor->tensor));
        }
        const float* internalData = nullptr;
        std::optional<TensorView> internalTensor;
        if (!carInternalState.is_none())
        {
            internalTensor.emplace(tensorData(carInternalState, "car_internal_state",
                { bankSize, env.getNCars(), CAR_INTERNAL_SIZE }, kDLFloat, 32, false));
            internalData = static_cast<const float*>(data(internalTensor->tensor));
        }

        const bool hasMatch = !blueScore.is_none();
        if (hasMatch != !orangeScore.is_none() || hasMatch != !episodeTicks.is_none())
        {
            throw py::value_error(
                "blue_score, orange_score and episode_ticks must be supplied together");
        }
        std::optional<TensorView> blue, orange, ticks;
        if (hasMatch)
        {
            blue.emplace(tensorData(blueScore, "blue_score", { bankSize }, kDLInt, 32, false));
            orange.emplace(tensorData(orangeScore, "orange_score", { bankSize }, kDLInt, 32, false));
            ticks.emplace(tensorData(episodeTicks, "episode_ticks", { bankSize }, kDLInt, 32, false));
        }
        if (nSelected == 0) return;

        if (mask)
        {
            std::vector<py::object> inputs = {
                maskTensor->capsule, ballPos.capsule, ballVel.capsule, ballAng.capsule,
                carPos.capsule, carRot.capsule, carVel.capsule, carAng.capsule, demoCapsule
            };
            if (sourceTensor) inputs.push_back(sourceTensor->capsule);
            if (boostTensor) inputs.push_back(boostTensor->capsule);
            if (internalTensor) inputs.push_back(internalTensor->capsule);
            if (hasMatch)
            {
                inputs.push_back(blue->capsule);
                inputs.push_back(orange->capsule);
                inputs.push_back(ticks->capsule);
            }

            pendingResets.push_back({ std::move(inputs), acquireEvent() });
        }

        const int bankCount = static_cast<int>(bankSize);

        io.resetBoostPads(env.getDeviceState(), selected, nSelected, mask);
        io.setBall(env.getDeviceState(),
            static_cast<const float*>(data(ballPos.tensor)),
            static_cast<const float*>(data(ballVel.tensor)),
            static_cast<const float*>(data(ballAng.tensor)),
            selected, nSelected, mask, false, source, bankCount);
        // setCar installs all poses before reconstructing suspension contacts,
        // including rays against other restored cars. It also clears touch history.
        io.setCar(env.getDeviceState(), env.getDeviceWorkspace(), env.getDeviceArena(),
            static_cast<const float*>(data(carPos.tensor)),
            static_cast<const float*>(data(carRot.tensor)),
            static_cast<const float*>(data(carVel.tensor)),
            static_cast<const float*>(data(carAng.tensor)),
            data(demo), byteDemoed, boostData, internalData,
            selected, nSelected, mask, source, bankCount);
        if (hasMatch)
        {
            io.setMatchState(env.getDeviceState(),
                static_cast<const int32_t*>(data(blue->tensor)),
                static_cast<const int32_t*>(data(orange->tensor)),
                static_cast<const int32_t*>(data(ticks->tensor)),
                selected, nSelected, mask, source, bankCount);
        }

        // Current outputs only: terminal successors/rewards/dones belong to step().
        io.packObs(env.getDeviceState(), mask);
        if (packState) io.packState(env.getDeviceState(), mask);
        io.packRawMatchState(env.getDeviceState(), mask);

        if (mask)
        {
            CUDA_CHECK(cudaEventRecord(pendingResets.back().complete, env.getStream()));
        }
        else
        {
            CUDA_CHECK(cudaStreamSynchronize(env.getStream()));
            for (auto& pending : pendingResets)
            {
                eventPool.push_back(pending.complete);
            }
            pendingResets.clear();
        }
    }

    void setMatchState(py::object blueScore, py::object orangeScore,
                       py::object episodeTicks, py::object simulationIndices)
    {
        int nSelected = env.getNSim();
        std::optional<TensorView> selection;
        const int64_t* selected = nullptr;
        if (!simulationIndices.is_none())
        {
            selection.emplace(selectionData(simulationIndices, nSelected));
            selected = static_cast<const int64_t*>(data(selection->tensor));
            nSelected = static_cast<int>(selection->tensor.shape[0]);
        }
        const auto blue = tensorData(blueScore, "blue_score",
            { nSelected }, kDLInt, 32);
        const auto orange = tensorData(orangeScore, "orange_score",
            { nSelected }, kDLInt, 32);
        const auto ticks = tensorData(episodeTicks, "episode_ticks",
            { nSelected }, kDLInt, 32);
        io.setMatchState(env.getDeviceState(),
            static_cast<const int32_t*>(data(blue.tensor)),
            static_cast<const int32_t*>(data(orange.tensor)),
            static_cast<const int32_t*>(data(ticks.tensor)), selected, nSelected);

        std::vector<py::capsule> inputs = {blue.capsule, orange.capsule, ticks.capsule};
        if (selection) inputs.push_back(selection->capsule);
        retainInputs(std::move(inputs));
    }

    void resetBoostPads(py::object simulationIndices)
    {
        int nSelected = env.getNSim();
        std::optional<TensorView> selection;
        const int64_t* selected = nullptr;
        if (!simulationIndices.is_none())
        {
            selection.emplace(selectionData(simulationIndices, nSelected));
            selected = static_cast<const int64_t*>(data(selection->tensor));
            nSelected = static_cast<int>(selection->tensor.shape[0]);
        }

        io.resetBoostPads(env.getDeviceState(), selected, nSelected);
        if (selection) retainInputs({selection->capsule});
    }

    py::object getObs()
    {
        return tensorToCapsule(io.getObsTensor());
    }

    py::object getTransitionObs()
    {
        return tensorToCapsule(io.getTransitionObsTensor());
    }

    py::object getState()
    {
        return tensorToCapsule(io.getStateTensor());
    }

    py::object getTransitionState()
    {
        return tensorToCapsule(io.getTransitionStateTensor());
    }

    py::object getRewards()
    {
        return tensorToCapsule(io.getRewardsTensor());
    }

    py::object getDones()
    {
        return tensorToCapsule(io.getDonesTensor());
    }

    EventState& getEvents() { return io.events; }

    py::object getScoreDifference()
    {
        return tensorToCapsule(io.getScoreDifferenceTensor());
    }

    py::object getEpisodeTicks()
    {
        return tensorToCapsule(io.getEpisodeTicksTensor());
    }

    py::object getTransitionScoreDifference()
    {
        return tensorToCapsule(io.getTransitionScoreDifferenceTensor());
    }

    py::object getTransitionEpisodeTicks()
    {
        return tensorToCapsule(io.getTransitionEpisodeTicksTensor());
    }

    py::object getOvertime() { return tensorToCapsule(io.getOvertimeTensor()); }
    py::object getTransitionOvertime() { return tensorToCapsule(io.getTransitionOvertimeTensor()); }
    py::object getTransitionCarTouches() { return tensorToCapsule(io.getTransitionCarTouchesTensor()); }

    int getObsDim() const { return io.getObsDim(); }
    int getActDim() const { return io.getActDim(); }
    int getNSim()   const { return env.getNSim();  }
    int getNCars()  const { return env.getNCars(); }
    uintptr_t getStream() const
    {
        return reinterpret_cast<uintptr_t>(env.getStream());
    }

    py::list getActionNvec() const
    {
        py::list cars;
        for (int c = 0; c < env.getNCars(); c++)
        {
            py::list nvec;
            for (int n : ACTION_NVECS) nvec.append(n);
            cars.append(nvec);
        }
        return cars;
    }

    void setMaxTicks(int ticks)
    {
        if (ticks < 1)
        {
            throw py::value_error("max_ticks must be at least 1");
        }
        io.setMaxTicks(ticks);
        destroyStepGraphs();
    }

    void setNoTouchTimeoutTicks(int ticks)
    {
        if (ticks < 0)
        {
            throw py::value_error("no_touch_timeout_ticks must be non-negative");
        }
        io.setNoTouchTimeoutTicks(ticks);
        destroyStepGraphs();
    }

    void setOvertimeTimeoutTicks(int ticks)
    {
        if (ticks < 1)
        {
            throw py::value_error("overtime_timeout_ticks must be at least 1");
        }
        io.setOvertimeTimeoutTicks(ticks);
        destroyStepGraphs();
    }

    int getFrameskip() const { return frameskip; }

    void setFrameskip(int ticks)
    {
        if (ticks < 1)
        {
            throw py::value_error("frameskip must be at least 1");
        }
        io.events.resize(ticks);
        frameskip = ticks;
        destroyStepGraphs();
    }

    bool getPackState() const { return packState; }

    void setPackState(bool enabled)
    {
        if (packState == enabled) return;
        packState = enabled;
        destroyStepGraphs();
        if (enabled)
        {
            io.packState(env.getDeviceState());
            io.packTransitionState(env.getDeviceState(), 1);
        }
    }

    bool getTransitionObsDoneOnly() const { return transitionObsDoneOnly; }

    void setTransitionObsDoneOnly(bool enabled)
    {
        if (transitionObsDoneOnly == enabled) return;
        transitionObsDoneOnly = enabled;
        destroyStepGraphs();
    }
};

PYBIND11_MODULE(_carl, m)
{
    m.doc() = "CARL: CUDA Rocket League simulation";

    const int actionFields = ACT_PER_CAR;
    py::tuple actionNvec(actionFields);
    py::tuple continuousLow(actionFields);
    py::tuple continuousHigh(actionFields);

    for (int field = 0; field < ACT_PER_CAR; field++)
    {
        actionNvec[field] = ACTION_NVECS[field];
        continuousLow[field] = CONTINUOUS_ACTION_LOW[field];
        continuousHigh[field] = CONTINUOUS_ACTION_MAX;
    }

    m.attr("ACTION_NVECS") = actionNvec;
    m.attr("ACTION_LOGITS") = ACTION_LOGITS;
    m.attr("CONTINUOUS_ACTION_LOW") = continuousLow;
    m.attr("CONTINUOUS_ACTION_HIGH") = continuousHigh;

    const auto nonNeutralLogits = [](ActionField field)
    {
        const int start = actionLogitOffset(field);
        return py::slice(py::int_(start + ACT_NON_NEUTRAL),
                         py::int_(start + ACTION_NVECS[field]), py::none());
    };

    const auto activeLogit = [](ActionField field)
    {
        return actionLogitOffset(field) + ACT_NON_NEUTRAL;
    };

    m.attr("ACTION_PITCH_LOGITS") = nonNeutralLogits(ACT_VERTICAL);
    m.attr("ACTION_AIR_ROLL_LOGITS") = nonNeutralLogits(ACT_AIR_ROLL);
    m.attr("ACTION_POWERSLIDE_LOGIT") = activeLogit(ACT_POWERSLIDE);
    m.attr("ACTION_BOOST_LOGIT") = activeLogit(ACT_BOOST);
    m.attr("ACTION_JUMP_LOGIT") = activeLogit(ACT_JUMP);

    m.attr("OBS_VECTOR_SIZE") = OBS_VECTOR_SIZE;
    m.attr("OBS_POS") = static_cast<int>(OBS_POS);
    m.attr("OBS_VEL") = static_cast<int>(OBS_VEL);
    m.attr("OBS_ANG") = static_cast<int>(OBS_ANG);
    m.attr("OBS_FORWARD") = static_cast<int>(OBS_FORWARD);
    m.attr("OBS_UP") = static_cast<int>(OBS_UP);
    m.attr("OBS_BOOST") = static_cast<int>(OBS_BOOST);
    m.attr("OBS_ON_GROUND") = static_cast<int>(OBS_ON_GROUND);
    m.attr("OBS_DEMOED") = static_cast<int>(OBS_DEMOED);
    m.attr("OBS_HAS_FLIPPED") = static_cast<int>(OBS_HAS_FLIPPED);
    m.attr("OBS_HAS_DOUBLE_JUMPED") = static_cast<int>(OBS_HAS_DOUBLE_JUMPED);
    m.attr("OBS_IS_BOOSTING") = static_cast<int>(OBS_IS_BOOSTING);
    m.attr("STATE_BALL_TOUCH") = static_cast<int>(STATE_BALL_TOUCH);
    m.attr("OBS_BALL") = OBS_BALL;
    m.attr("OBS_PER_CAR") = OBS_PER_CAR;
    m.attr("STATE_PER_CAR") = STATE_PER_CAR;
    m.attr("NUM_BOOST_PADS") = NUM_BOOST_PADS;
    m.attr("OBS_BOOST_PADS") = OBS_BOOST_PADS;
    m.attr("OBS_RELATIVE_EGO_BALL") = OBS_RELATIVE_EGO_BALL;
    m.attr("OBS_RELATIVE_PER_OTHER_CAR") = OBS_RELATIVE_PER_OTHER_CAR;
    m.attr("OBS_RELATIVE_GOALS") = OBS_RELATIVE_GOALS;
    m.attr("OBS_EGO_DODGE") = OBS_EGO_DODGE;
    m.attr("OBS_EGO_BOOST_INDEX") = OBS_BALL + OBS_BOOST;
    m.attr("OBS_EGO_ON_GROUND_INDEX") = OBS_BALL + OBS_ON_GROUND;
    m.attr("OBS_EGO_FLIP_INDEX") = OBS_EGO_FLIP_INDEX;
    m.attr("OBS_EGO_CONTROLLER") = OBS_EGO_CONTROLLER;
    m.attr("OBS_PREVIOUS_CONTROLS") = OBS_PREVIOUS_CONTROLS;
    m.attr("OBS_CONTROLLER_VERSION") = OBS_CONTROLLER_VERSION;
    m.attr("CAR_INTERNAL_SIZE") = static_cast<int>(CAR_INTERNAL_SIZE);
    m.attr("OBS_EGO_DODGE_TIME_INDEX") = OBS_EGO_DODGE_TIME_INDEX;

    m.attr("EVENT_BALL_TOUCH") = static_cast<int>(EVENT_BALL_TOUCH);
    m.attr("EVENT_JUMP") = static_cast<int>(EVENT_JUMP);
    m.attr("EVENT_DOUBLE_JUMP") = static_cast<int>(EVENT_DOUBLE_JUMP);
    m.attr("EVENT_DODGE") = static_cast<int>(EVENT_DODGE);
    m.attr("EVENT_CONTACT_SURFACE") = static_cast<int>(EVENT_CONTACT_SURFACE);
    m.attr("EVENT_FLIP_RESET") = static_cast<int>(EVENT_FLIP_RESET);
    m.attr("EVENT_DEMOED") = static_cast<int>(EVENT_DEMOED);
    m.attr("EVENT_GOAL") = static_cast<int>(EVENT_GOAL);
    m.attr("EVENT_CEILING_BODY_CONTACT") = static_cast<int>(EVENT_CEILING_BODY_CONTACT);
    m.attr("EVENT_LEAVE_SURFACE") = static_cast<int>(EVENT_LEAVE_SURFACE);
    m.attr("EVENT_BALL_ACCELERATES") = static_cast<int>(EVENT_BALL_ACCELERATES);
    m.attr("ARENA_FLOOR") = static_cast<int>(ARENA_FLOOR);
    m.attr("ARENA_SIDE_WALL") = static_cast<int>(ARENA_SIDE_WALL);
    m.attr("ARENA_BACK_WALL") = static_cast<int>(ARENA_BACK_WALL);
    m.attr("ARENA_CEILING") = static_cast<int>(ARENA_CEILING);
    m.attr("ARENA_OTHER") = static_cast<int>(ARENA_OTHER);
    m.attr("TOUCH_FRONT") = static_cast<int>(TOUCH_FRONT);
    m.attr("TOUCH_REAR") = static_cast<int>(TOUCH_REAR);
    m.attr("TOUCH_LEFT") = static_cast<int>(TOUCH_LEFT);
    m.attr("TOUCH_RIGHT") = static_cast<int>(TOUCH_RIGHT);
    m.attr("TOUCH_ROOF") = static_cast<int>(TOUCH_ROOF);
    m.attr("TOUCH_UNDERSIDE") = static_cast<int>(TOUCH_UNDERSIDE);

    m.attr("PHYS_TICKS_PER_SECOND") = PHYS_TICKS_PER_SECOND;
    m.attr("PHYS_DT") = PHYS_DT;
    m.attr("DOUBLEJUMP_MAX_DELAY") = DOUBLEJUMP_MAX_DELAY;
    m.attr("REGULATION_TICKS") = REGULATION_TICKS;
    m.attr("OBS_POSITION_SCALE") = py::make_tuple(
        OBS_POSITION_SCALE.x, OBS_POSITION_SCALE.y, OBS_POSITION_SCALE.z);
    m.attr("BALL_MAX_SPEED") = BALL_MAX_SPEED;
    m.attr("BALL_MAX_ANG_SPEED") = BALL_MAX_ANG_SPEED;
    m.attr("CAR_MAX_SPEED") = CAR_MAX_SPEED;
    m.attr("CAR_MAX_ANG_SPEED") = CAR_MAX_ANG_SPEED;
    m.attr("CAR_REST_Z") = CAR_REST_Z;
    m.attr("BALL_REST_Z") = BALL_REST_Z;
    m.attr("BALL_KICKOFF_Z") = BALL_KICKOFF_Z;
    m.attr("ARENA_MIN") = py::make_tuple(ARENA_MIN.x, ARENA_MIN.y, ARENA_MIN.z);
    m.attr("ARENA_MAX") = py::make_tuple(ARENA_MAX.x, ARENA_MAX.y, ARENA_MAX.z);
    m.attr("SOCCAR_SIDE_WALL") = SOCCAR_SIDE_WALL;
    m.attr("SOCCAR_BACK_WALL") = SOCCAR_BACK_WALL;
    m.attr("SOCCAR_CEILING") = SOCCAR_CEILING;
    m.attr("CAR_INTERNAL_SIZE") = static_cast<int>(CAR_INTERNAL_SIZE);
    m.attr("CAR_INT_ON_GROUND") = static_cast<int>(CAR_INT_ON_GROUND);
    m.attr("BOOST_MAX") = BOOST_MAX;

    py::tuple boostPadPositions(NUM_BOOST_PADS);
    for (int pad = 0; pad < NUM_BOOST_PADS; pad++)
    {
        const Vec3& pos = BOOST_PADS[pad].pos;
        boostPadPositions[pad] = py::make_tuple(pos.x, pos.y, pos.z);
    }
    m.attr("BOOST_PAD_POSITIONS") = boostPadPositions;

    py::class_<EventState>(m, "EventState")
        .def("acquire", &EventState::acquire, py::arg("stream"))
        .def_property_readonly("enabled", &EventState::enabled)
        .def_property_readonly("touches_enabled", &EventState::touchesEnabled)
        .def("get_car_flags", [](EventState& e) {
            return eventTensor(e.carFlags, e.carShape, 2);
        })
        .def("get_car_surface_contacted", [](EventState& e) {
            return eventTensor(e.carSurfaceContacted, e.carShape, 2);
        })
        .def("get_car_surface_left", [](EventState& e) {
            return eventTensor(e.carSurfaceLeft, e.carShape, 2);
        })
        .def("get_ball_flags", [](EventState& e) {
            return eventTensor(e.ballFlags, e.ballShape, 1);
        })
        .def("get_ball_surface_entered", [](EventState& e) {
            return eventTensor(e.ballSurfaceEntered, e.ballShape, 1);
        })
        .def("get_ball_surface_left", [](EventState& e) {
            return eventTensor(e.ballSurfaceLeft, e.ballShape, 1);
        })
        .def("get_goal_side", [](EventState& e) {
            return eventTensor(e.goalSide, e.ballShape, 1);
        })
        .def("get_ball_speed_change", [](EventState& e) {
            return eventTensor(e.ballSpeedChange, e.ballShape, 1);
        })
        .def("get_ball_touch_surfaces", [](EventState& e) {
            return eventTensor(e.touchSurfaces, e.carShape, 2);
        })
        .def("get_ball_touch_tick_surfaces", [](EventState& e) {
            return eventTensor(e.touchTickSurfaces, e.touchTickShape, 3);
        })
        .def("get_ball_touch_tick_speed", [](EventState& e) {
            return eventTensor(e.touchTickSpeed, e.touchTickShape, 3);
        })
        .def("get_ball_touch_tick_speed_before", [](EventState& e) {
            return eventTensor(e.touchTickSpeedBefore, e.touchTickShape, 3);
        });

    py::class_<EnvWrapper>(m, "Env")
        .def(py::init<int, int, int, int, int, bool, bool, bool, bool, bool, bool, bool, bool>(),
             py::arg("n_sim"), py::arg("n_blue"),
             py::arg("n_orange"), py::arg("seed"),
             py::arg("frameskip") = 1,
             py::arg("invert_orange") = true,
             py::arg("normalize") = false,
             py::arg("previous_controls") = false,
             py::arg("capture_ball_touches") = false,
             py::arg("capture_events") = false,
             py::arg("boost_pad_timers") = false,
             py::arg("pack_state") = true,
             py::arg("transition_obs_done_only") = false)
        .def_property_readonly("events", &EnvWrapper::getEvents,
             py::return_value_policy::reference_internal)

        .def("step",  &EnvWrapper::step, py::arg("actions"))
        .def("step_continuous", &EnvWrapper::stepContinuous, py::arg("actions"))
        .def("reset", &EnvWrapper::reset)
        .def("reset_selected", &EnvWrapper::resetSelected, py::arg("mask"))

        .def("apply_reset_state", &EnvWrapper::applyResetState,
             py::arg("ball_position"),
             py::arg("ball_velocity"),
             py::arg("ball_angular_velocity"),
             py::arg("car_position"),
             py::arg("car_rotation"),
             py::arg("car_velocity"),
             py::arg("car_angular_velocity"),
             py::arg("car_demoed"),
             py::arg("car_boost") = py::none(),
             py::arg("car_internal_state") = py::none(),
             py::arg("blue_score") = py::none(),
             py::arg("orange_score") = py::none(),
             py::arg("episode_ticks") = py::none(),
             py::arg("simulation_indices") = py::none(),
             py::arg("reset_mask") = py::none(),
             py::arg("source_indices") = py::none())

        .def("set_ball", &EnvWrapper::setBall,
             py::arg("position"),
             py::arg("velocity"),
             py::arg("angular_velocity"),
             py::arg("simulation_indices") = py::none())
        .def("set_car", &EnvWrapper::setCar,
             py::arg("position"),
             py::arg("rotation"),
             py::arg("velocity"),
             py::arg("angular_velocity"),
             py::arg("demoed"),
             py::arg("boost") = py::none(),
             py::arg("internal_state") = py::none(),
             py::arg("simulation_indices") = py::none())

        .def("get_obs",              &EnvWrapper::getObs)
        .def("get_transition_obs",   &EnvWrapper::getTransitionObs)
        .def("get_state",            &EnvWrapper::getState)
        .def("get_transition_state", &EnvWrapper::getTransitionState)
        .def("get_rewards",          &EnvWrapper::getRewards)
        .def("get_dones",            &EnvWrapper::getDones)
        .def("set_match_state",      &EnvWrapper::setMatchState,
              py::arg("blue_score"), py::arg("orange_score"),
              py::arg("episode_ticks"), py::arg("simulation_indices") = py::none())
        .def("reset_boost_pads", &EnvWrapper::resetBoostPads,
             py::arg("simulation_indices") = py::none())

        .def("get_score_difference",            &EnvWrapper::getScoreDifference)
        .def("get_episode_ticks",               &EnvWrapper::getEpisodeTicks)
        .def("get_transition_score_difference", &EnvWrapper::getTransitionScoreDifference)
        .def("get_transition_episode_ticks",    &EnvWrapper::getTransitionEpisodeTicks)
        .def("get_overtime",                    &EnvWrapper::getOvertime)
        .def("get_transition_overtime",         &EnvWrapper::getTransitionOvertime)
        .def("get_transition_car_touches",      &EnvWrapper::getTransitionCarTouches)

        .def_property("max_ticks", nullptr, &EnvWrapper::setMaxTicks)
        .def_property("overtime_timeout_ticks", nullptr,
                      &EnvWrapper::setOvertimeTimeoutTicks)
        .def_property("no_touch_timeout_ticks", nullptr,
                      &EnvWrapper::setNoTouchTimeoutTicks)
        .def_property("frameskip", &EnvWrapper::getFrameskip,
                      &EnvWrapper::setFrameskip)
        .def_property("pack_state", &EnvWrapper::getPackState,
                      &EnvWrapper::setPackState)
        .def_property("transition_obs_done_only",
                      &EnvWrapper::getTransitionObsDoneOnly,
                      &EnvWrapper::setTransitionObsDoneOnly)

        .def_property_readonly("obs_dim",     &EnvWrapper::getObsDim)
        .def_property_readonly("act_dim",     &EnvWrapper::getActDim)
        .def_property_readonly("action_nvec", &EnvWrapper::getActionNvec)
        .def_property_readonly("n_sim",       &EnvWrapper::getNSim)
        .def_property_readonly("n_cars",      &EnvWrapper::getNCars)
        .def_property_readonly("stream",      &EnvWrapper::getStream);
}
