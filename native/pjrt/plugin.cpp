// PJRT C API plugin for the `metal` platform: the system's Apple GPU as one
// device with one memory, buffers in shared MTLBuffers on unified memory.
// Executions complete asynchronously; buffers track the work that defines and
// uses them. Functions left null in the API table are unsupported.
// Compilation and execution are in executable.cpp.
#include "plugin.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <deque>
#include <list>
#include <unordered_map>
#include <vector>

#include "errors.h"
#include "metal.h"
#include "runtime.h"

namespace {

constexpr char kPlatformName[] = "metal";
constexpr char kPlatformVersion[] = "palladium 0.1.0";
constexpr char kMemoryKind[] = "device";

const Error& as_error(const PJRT_Error* e) { return *static_cast<const Error*>(e); }

const PJRT_Error_FunctionTable kErrorTable = {
    PJRT_Error_FunctionTable_STRUCT_SIZE,
    PJRT_Error_STRUCT_SIZE,
    nullptr,
    [](PJRT_Error* e) { delete static_cast<Error*>(e); },
    [](const PJRT_Error* e, const char** message, size_t* size) {
        *message = as_error(e).message.data();
        *size = as_error(e).message.size();
    },
    [](const PJRT_Error* e) { return as_error(e).code; },
    [](const PJRT_Error*, PJRT_Error_PayloadVisitor, void*) {},
};

const PJRT_Memory_FunctionTable kMemoryTable = {
    PJRT_Memory_FunctionTable_STRUCT_SIZE,
    nullptr,
    PJRT_Memory_STRUCT_SIZE,
    [](PJRT_Memory* m, const void* key) -> void* {
        auto* memory = static_cast<Memory*>(m);
        std::lock_guard lock(memory->mutex);
        auto it = memory->user_data.find(key);
        return it == memory->user_data.end() ? nullptr : it->second.first;
    },
    [](PJRT_Memory* m, const void* key, void* data, void (*dtor)(void*)) {
        auto* memory = static_cast<Memory*>(m);
        std::lock_guard lock(memory->mutex);
        auto [it, inserted] = memory->user_data.try_emplace(key, data, dtor);
        if (!inserted) {
            if (it->second.second) it->second.second(it->second.first);
            it->second = {data, dtor};
        }
    },
};

}  // namespace

PJRT_Error* error(PJRT_Error_Code code, std::string message) {
    auto* e = new Error;
    e->vtable = &kErrorTable;
    e->code = code;
    e->message = std::move(message);
    return e;
}

size_t element_size(PJRT_Buffer_Type type) {
    switch (type) {
        case PJRT_Buffer_Type_PRED:
        case PJRT_Buffer_Type_S8:
        case PJRT_Buffer_Type_U8:
        case PJRT_Buffer_Type_F8E5M2:
        case PJRT_Buffer_Type_F8E4M3FN:
        case PJRT_Buffer_Type_F8E4M3B11FNUZ:
        case PJRT_Buffer_Type_F8E5M2FNUZ:
        case PJRT_Buffer_Type_F8E4M3FNUZ:
        case PJRT_Buffer_Type_F8E4M3:
        case PJRT_Buffer_Type_F8E3M4:
        case PJRT_Buffer_Type_F8E8M0FNU:
            return 1;
        case PJRT_Buffer_Type_S16:
        case PJRT_Buffer_Type_U16:
        case PJRT_Buffer_Type_F16:
        case PJRT_Buffer_Type_BF16:
            return 2;
        case PJRT_Buffer_Type_S32:
        case PJRT_Buffer_Type_U32:
        case PJRT_Buffer_Type_F32:
            return 4;
        case PJRT_Buffer_Type_S64:
        case PJRT_Buffer_Type_U64:
        case PJRT_Buffer_Type_F64:
        case PJRT_Buffer_Type_C64:
            return 8;
        case PJRT_Buffer_Type_C128:
            return 16;
        default:
            return 0;
    }
}

size_t byte_size(const PJRT_Buffer* buffer) {
    size_t n = element_size(buffer->type);
    for (int64_t d : buffer->dims) n *= (size_t)d;
    return n;
}

std::shared_ptr<Completion> Completion::done() {
    static const auto completed = [] {
        auto c = std::make_shared<Completion>();
        c->set();
        return c;
    }();
    return completed;
}

std::shared_ptr<Completion> Completion::join(
    std::vector<std::shared_ptr<Completion>> dependencies) {
    std::vector<std::shared_ptr<Completion>> unique;
    const auto finished = done();
    for (auto& dependency : dependencies) {
        if (dependency != finished &&
            std::find(unique.begin(), unique.end(), dependency) == unique.end()) {
            unique.push_back(std::move(dependency));
        }
    }
    if (unique.empty()) return done();
    if (unique.size() == 1) return unique.front();
    struct Pending {
        std::mutex mutex;
        size_t remaining;
        std::vector<std::shared_ptr<Completion>> dependencies;
        std::shared_ptr<Completion> result = std::make_shared<Completion>();
    };
    auto pending = std::make_shared<Pending>();
    pending->remaining = unique.size();
    pending->dependencies = std::move(unique);
    for (const auto& dependency : pending->dependencies) {
        dependency->then([pending] {
            {
                std::lock_guard lock(pending->mutex);
                if (--pending->remaining) return;
            }
            // Every dependency is now ready, even if its callback ran later
            // than a consumer's GPU completion handler. Never block a Metal
            // callback thread waiting for another callback to run.
            for (const auto& dependency : pending->dependencies) {
                if (auto* e = dependency->error()) {
                    const auto* failure = static_cast<Error*>(e);
                    pending->result->set(failure->code, failure->message);
                    delete failure;
                    return;
                }
            }
            pending->result->set();
        });
    }
    return pending->result;
}

void Completion::set(PJRT_Error_Code code, std::string message) {
    std::vector<std::function<void()>> callbacks;
    {
        std::lock_guard lock(mutex_);
        ready_ = true;
        code_ = code;
        message_ = std::move(message);
        callbacks.swap(callbacks_);
    }
    cv_.notify_all();
    for (auto& f : callbacks) f();
}

bool Completion::ready() {
    std::lock_guard lock(mutex_);
    return ready_;
}

void Completion::wait() {
    std::unique_lock lock(mutex_);
    cv_.wait(lock, [this] { return ready_; });
}

PJRT_Error* Completion::error() {
    std::lock_guard lock(mutex_);
    return code_ == PJRT_Error_Code_OK ? nullptr : ::error(code_, message_);
}

void Completion::then(std::function<void()> f) {
    {
        std::lock_guard lock(mutex_);
        if (!ready_) {
            callbacks_.push_back(std::move(f));
            return;
        }
    }
    f();
}

namespace {

// Free buffers by requested size, up to half of the device's recommended
// working set (PALLADIUM_POOL_BYTES overrides it, and 0 disables the pool):
// a training step's arena is one buffer of several gigabytes, and one that
// does not fit is allocated and zeroed again on every step. A release that
// does not fit evicts the oldest free buffers, so sizes a program stopped
// using do not keep new sizes out. Leaked, so buffers destroyed during
// static destruction can still return to it.
struct Pool {
    using Free = std::list<std::unique_ptr<Buffer>>;
    std::mutex mutex;
    Free lru;                                                        // oldest release first
    std::unordered_map<size_t, std::deque<Free::iterator>> by_size;  // oldest first
    size_t bytes = 0, limit = 0;
    PoolCounters counters{};

    // The newest free buffer of `size` bytes, or null.
    std::unique_ptr<Buffer> take(size_t size) {
        auto bucket = by_size.find(size);
        if (bucket == by_size.end()) return nullptr;
        Free::iterator node = bucket->second.back();
        bucket->second.pop_back();
        if (bucket->second.empty()) by_size.erase(bucket);
        std::unique_ptr<Buffer> buffer = std::move(*node);
        lru.erase(node);
        bytes -= size;
        return buffer;
    }

    void clear() {
        lru.clear();
        by_size.clear();
        bytes = 0;
    }
};

Pool& pool() {
    static Pool* p = [] {
        auto* p = new Pool;
        p->limit =
            env_bytes("PALLADIUM_POOL_BYTES", runtime().recommended_max_working_set_size() / 2);
        return p;
    }();
    return *p;
}

// Buffers come from a pool keyed by size: GPU allocations cost tens of
// microseconds and are zeroed. Each dispatch retains the storage it uses;
// only the final owner returns it to the pool.
std::unique_ptr<Buffer> acquire(size_t size_bytes) {
    Pool& p = pool();
    {
        std::lock_guard lock(p.mutex);
        if (auto buffer = p.take(size_bytes)) {
            ++p.counters.hits;
            return buffer;
        }
    }
    auto start = std::chrono::steady_clock::now();
    std::unique_ptr<Buffer> buffer;
    try {
        buffer = std::make_unique<Buffer>(runtime().device(), size_bytes);
    } catch (const AllocationError&) {
        std::lock_guard lock(p.mutex);  // retry with the pool given back
        p.clear();
    }
    if (!buffer) buffer = std::make_unique<Buffer>(runtime().device(), size_bytes);
    std::lock_guard lock(p.mutex);
    ++p.counters.misses;
    p.counters.miss_bytes += size_bytes;
    p.counters.miss_seconds += std::chrono::steady_clock::now() - start;
    return buffer;
}

// Return `owned` to the pool, evicting the oldest free buffers to make room.
void release(std::unique_ptr<Buffer> owned) {
    std::vector<std::unique_ptr<Buffer>> evicted;  // freed after the lock is released
    Pool& p = pool();
    std::lock_guard lock(p.mutex);
    size_t size = owned->size();
    if (size > p.limit) {
        ++p.counters.dropped;
        return;
    }
    while (p.bytes + size > p.limit) {
        // The globally oldest buffer is also the oldest of its size.
        size_t oldest = p.lru.front()->size();
        auto bucket = p.by_size.find(oldest);
        bucket->second.pop_front();
        if (bucket->second.empty()) p.by_size.erase(bucket);
        evicted.push_back(std::move(p.lru.front()));
        p.lru.pop_front();
        p.bytes -= oldest;
        ++p.counters.dropped;
    }
    p.bytes += size;
    p.lru.push_back(std::move(owned));
    p.by_size[size].push_back(std::prev(p.lru.end()));
}

}  // namespace

PoolCounters pool_counters(bool reset) {
    Pool& p = pool();
    std::lock_guard lock(p.mutex);
    PoolCounters counters = p.counters;
    if (reset) p.counters = {};
    return counters;
}

std::shared_ptr<Buffer> make_storage(size_t size_bytes) {
    return {acquire(size_bytes).release(),
            [](Buffer* storage) { release(std::unique_ptr<Buffer>(storage)); }};
}

PJRT_Error* make_buffer(PJRT_Device* device, PJRT_Buffer_Type type, const int64_t* dims,
                        size_t num_dims, PJRT_Buffer** out, std::shared_ptr<Buffer> storage) {
    if (!element_size(type)) {
        return error(
            PJRT_Error_Code_UNIMPLEMENTED,
            "metal: buffers of PJRT element type " + std::to_string(type) + " are not supported");
    }
    auto buffer = std::make_unique<PJRT_Buffer>();
    buffer->device = device;
    buffer->type = type;
    buffer->dims.assign(dims, dims + num_dims);
    for (size_t i = num_dims; i-- > 0;) buffer->minor_to_major.push_back((int64_t)i);
    try {
        buffer->storage = storage ? std::move(storage) : make_storage(byte_size(buffer.get()));
    } catch (const AllocationError& e) {
        return error(PJRT_Error_Code_RESOURCE_EXHAUSTED, e.what());
    }
    *out = buffer.release();
    return nullptr;
}

PJRT_Error* deleted(const PJRT_Buffer* buffer) {
    return buffer->storage
               ? nullptr
               : error(PJRT_Error_Code_FAILED_PRECONDITION, "metal: the buffer has been deleted");
}

PJRT_Error* wait_ready(const PJRT_Buffer* buffer) {
    if (PJRT_Error* e = deleted(buffer)) return e;
    buffer->ready->wait();
    return buffer->ready->error();
}

namespace {

Memory* as_memory(PJRT_Memory* m) { return static_cast<Memory*>(m); }

// Copies a strided host array into dense row-major memory, one memcpy per
// dense block.
void copy_strided(char* dst, const char* src, const int64_t* dims, const int64_t* strides,
                  size_t rank, size_t element) {
    size_t size = element;
    bool dense = true;
    for (size_t i = rank; i-- > 0;) {
        dense = dense && (dims[i] == 1 || strides[i] == (int64_t)size);
        size *= (size_t)dims[i];
    }
    if (dense || size == 0) {
        std::memcpy(dst, src, size);
        return;
    }
    size_t inner = size / (size_t)dims[0];
    for (int64_t i = 0; i < dims[0]; ++i) {
        copy_strided(dst + i * inner, src + i * strides[0], dims + 1, strides + 1, rank - 1,
                     element);
    }
}

bool is_row_major(const PJRT_Buffer_MemoryLayout* layout, size_t rank) {
    if (!layout) return true;
    if (layout->type != PJRT_Buffer_MemoryLayout_Type_Tiled || layout->tiled.num_tiles) {
        return false;
    }
    for (size_t i = 0; i < layout->tiled.minor_to_major_size; ++i) {
        if (layout->tiled.minor_to_major[i] != (int64_t)(rank - 1 - i)) return false;
    }
    return true;
}

PJRT_Error* copy_buffer(const PJRT_Buffer* src, PJRT_Device* device, PJRT_Buffer** out) {
    if (PJRT_Error* e = wait_ready(src)) return e;
    if (PJRT_Error* e = make_buffer(device, src->type, src->dims.data(), src->dims.size(), out)) {
        return e;
    }
    std::memcpy((*out)->storage->contents(), src->storage->contents(), byte_size(src));
    return nullptr;
}

constexpr char kStablehloVersion[] = "stablehlo_current_version";
int64_t stablehlo_version[3] = {-1, -1, -1};

}  // namespace

extern "C" {

// The StableHLO version of the jaxlib that compiles: palladium._pjrt sets it
// before jax creates the client.
__attribute__((visibility("default"))) void palladium_pjrt_set_stablehlo_version(int64_t major,
                                                                                 int64_t minor,
                                                                                 int64_t patch) {
    stablehlo_version[0] = major;
    stablehlo_version[1] = minor;
    stablehlo_version[2] = patch;
}

}  // extern "C"

namespace {

PJRT_Api make_api() {
    PJRT_Api api{};
    api.struct_size = PJRT_Api_STRUCT_SIZE;
    api.pjrt_api_version = {PJRT_Api_Version_STRUCT_SIZE, nullptr, PJRT_API_MAJOR, PJRT_API_MINOR};

    api.PJRT_Error_Destroy = [](PJRT_Error_Destroy_Args* args) {
        delete static_cast<Error*>(args->error);
    };
    api.PJRT_Error_Message = [](PJRT_Error_Message_Args* args) {
        args->message = as_error(args->error).message.data();
        args->message_size = as_error(args->error).message.size();
    };
    api.PJRT_Error_GetCode = [](PJRT_Error_GetCode_Args* args) -> PJRT_Error* {
        args->code = as_error(args->error).code;
        return nullptr;
    };
    api.PJRT_Error_ForEachPayload = [](PJRT_Error_ForEachPayload_Args*) -> PJRT_Error* {
        return nullptr;
    };

    api.PJRT_Plugin_Initialize = [](PJRT_Plugin_Initialize_Args*) -> PJRT_Error* {
        return nullptr;
    };
    // Without a version, jaxlib serializes programs for a StableHLO release
    // months old, which rejects newer ops. The compiler reads programs with
    // jaxlib's own bindings, so it reports that version here.
    api.PJRT_Plugin_Attributes = [](PJRT_Plugin_Attributes_Args* args) -> PJRT_Error* {
        static PJRT_NamedValue attribute;
        args->attributes = nullptr;
        args->num_attributes = 0;
        if (stablehlo_version[0] < 0) return nullptr;
        attribute = PJRT_NamedValue{};
        attribute.struct_size = PJRT_NamedValue_STRUCT_SIZE;
        attribute.name = kStablehloVersion;
        attribute.name_size = std::strlen(kStablehloVersion);
        attribute.type = PJRT_NamedValue_kInt64List;
        attribute.int64_array_value = stablehlo_version;
        attribute.value_size = 3;
        args->attributes = &attribute;
        args->num_attributes = 1;
        return nullptr;
    };

    api.PJRT_Event_Destroy = [](PJRT_Event_Destroy_Args* args) -> PJRT_Error* {
        delete args->event;
        return nullptr;
    };
    api.PJRT_Event_IsReady = [](PJRT_Event_IsReady_Args* args) -> PJRT_Error* {
        args->is_ready = args->event->completion->ready();
        return nullptr;
    };
    api.PJRT_Event_Error = [](PJRT_Event_Error_Args* args) -> PJRT_Error* {
        return args->event->completion->error();
    };
    api.PJRT_Event_Await = [](PJRT_Event_Await_Args* args) -> PJRT_Error* {
        args->event->completion->wait();
        return args->event->completion->error();
    };
    // The callback owns the error it receives.
    api.PJRT_Event_OnReady = [](PJRT_Event_OnReady_Args* args) -> PJRT_Error* {
        std::shared_ptr<Completion> c = args->event->completion;
        c->then([c, callback = args->callback, user_arg = args->user_arg] {
            callback(c->error(), user_arg);
        });
        return nullptr;
    };

    api.PJRT_Client_Create = [](PJRT_Client_Create_Args* args) -> PJRT_Error* {
        try {
            MetalRuntime& rt = runtime();
            auto client = std::make_unique<PJRT_Client>();
            client->device.memory.vtable = &kMemoryTable;
            client->device.memory.device = &client->device;
            PJRT_DeviceDescription& d = client->device.description;
            d.kind = rt.device_name();
            d.debug_string = "METAL_0";
            d.to_string = "MetalDevice(id=0, kind=" + d.kind + ")";
            d.apple_gpu_family = rt.apple_gpu_family();
            PJRT_NamedValue& family = d.attributes[0];
            family = {};
            family.struct_size = PJRT_NamedValue_STRUCT_SIZE;
            family.name = "apple_gpu_family";
            family.name_size = std::strlen(family.name);
            family.type = PJRT_NamedValue_kInt64;
            family.int64_value = d.apple_gpu_family;
            family.value_size = 1;
            args->client = client.release();
            return nullptr;
        } catch (const NoDeviceError& e) {
            return error(PJRT_Error_Code_UNAVAILABLE, e.what());
        }
    };
    api.PJRT_Client_Destroy = [](PJRT_Client_Destroy_Args* args) -> PJRT_Error* {
        delete args->client;
        return nullptr;
    };
    api.PJRT_Client_PlatformName = [](PJRT_Client_PlatformName_Args* args) -> PJRT_Error* {
        args->platform_name = kPlatformName;
        args->platform_name_size = std::strlen(kPlatformName);
        return nullptr;
    };
    api.PJRT_Client_ProcessIndex = [](PJRT_Client_ProcessIndex_Args* args) -> PJRT_Error* {
        args->process_index = 0;
        return nullptr;
    };
    api.PJRT_Client_PlatformVersion = [](PJRT_Client_PlatformVersion_Args* args) -> PJRT_Error* {
        args->platform_version = kPlatformVersion;
        args->platform_version_size = std::strlen(kPlatformVersion);
        return nullptr;
    };
    api.PJRT_Client_Devices = [](PJRT_Client_Devices_Args* args) -> PJRT_Error* {
        args->devices = &args->client->device_ptr;
        args->num_devices = 1;
        return nullptr;
    };
    api.PJRT_Client_AddressableDevices =
        [](PJRT_Client_AddressableDevices_Args* args) -> PJRT_Error* {
        args->addressable_devices = &args->client->device_ptr;
        args->num_addressable_devices = 1;
        return nullptr;
    };
    api.PJRT_Client_LookupDevice = [](PJRT_Client_LookupDevice_Args* args) -> PJRT_Error* {
        if (args->id != 0) {
            return error(PJRT_Error_Code_INVALID_ARGUMENT,
                         "metal: no device with id " + std::to_string(args->id));
        }
        args->device = &args->client->device;
        return nullptr;
    };
    api.PJRT_Client_LookupAddressableDevice =
        [](PJRT_Client_LookupAddressableDevice_Args* args) -> PJRT_Error* {
        if (args->local_hardware_id != 0) {
            return error(PJRT_Error_Code_INVALID_ARGUMENT,
                         "metal: no device with local hardware id " +
                             std::to_string(args->local_hardware_id));
        }
        args->addressable_device = &args->client->device;
        return nullptr;
    };
    api.PJRT_Client_AddressableMemories =
        [](PJRT_Client_AddressableMemories_Args* args) -> PJRT_Error* {
        args->addressable_memories = &args->client->device.memory_ptr;
        args->num_addressable_memories = 1;
        return nullptr;
    };
    api.PJRT_Client_DefaultDeviceAssignment =
        [](PJRT_Client_DefaultDeviceAssignment_Args* args) -> PJRT_Error* {
        if (args->num_replicas * args->num_partitions != 1) {
            return error(PJRT_Error_Code_INVALID_ARGUMENT,
                         "metal: one device, so one replica and one partition");
        }
        args->default_assignment[0] = 0;
        return nullptr;
    };
    api.PJRT_Client_TopologyDescription =
        [](PJRT_Client_TopologyDescription_Args* args) -> PJRT_Error* {
        args->topology = &args->client->topology;
        return nullptr;
    };

    api.PJRT_Client_BufferFromHostBuffer =
        [](PJRT_Client_BufferFromHostBuffer_Args* args) -> PJRT_Error* {
        if (args->device_layout && !is_row_major(args->device_layout, args->num_dims)) {
            return error(PJRT_Error_Code_UNIMPLEMENTED,
                         "metal: device buffers are dense and row-major");
        }
        PJRT_Device* device = args->device   ? args->device
                              : args->memory ? as_memory(args->memory)->device
                                             : &args->client->device;
        PJRT_Buffer* buffer;
        if (PJRT_Error* e = make_buffer(device, args->type, args->dims, args->num_dims, &buffer)) {
            return e;
        }
        // Always a copy, so the host data is free once this returns.
        auto* dst = (char*)buffer->storage->contents();
        if (args->byte_strides && args->num_byte_strides) {
            copy_strided(dst, (const char*)args->data, args->dims, args->byte_strides,
                         args->num_dims, element_size(args->type));
        } else {
            std::memcpy(dst, args->data, byte_size(buffer));
        }
        args->done_with_host_buffer = new PJRT_Event{Completion::done()};
        args->buffer = buffer;
        return nullptr;
    };
    api.PJRT_Client_CreateUninitializedBuffer =
        [](PJRT_Client_CreateUninitializedBuffer_Args* args) -> PJRT_Error* {
        PJRT_Device* device = args->device ? args->device : &args->client->device;
        return make_buffer(device, args->shape_element_type, args->shape_dims, args->shape_num_dims,
                           &args->buffer);
    };

    api.PJRT_TopologyDescription_Destroy =
        [](PJRT_TopologyDescription_Destroy_Args*) -> PJRT_Error* { return nullptr; };
    api.PJRT_TopologyDescription_PlatformName =
        [](PJRT_TopologyDescription_PlatformName_Args* args) -> PJRT_Error* {
        args->platform_name = kPlatformName;
        args->platform_name_size = std::strlen(kPlatformName);
        return nullptr;
    };
    api.PJRT_TopologyDescription_PlatformVersion =
        [](PJRT_TopologyDescription_PlatformVersion_Args* args) -> PJRT_Error* {
        args->platform_version = kPlatformVersion;
        args->platform_version_size = std::strlen(kPlatformVersion);
        return nullptr;
    };
    api.PJRT_TopologyDescription_GetDeviceDescriptions =
        [](PJRT_TopologyDescription_GetDeviceDescriptions_Args* args) -> PJRT_Error* {
        args->descriptions = &args->topology->description;
        args->num_descriptions = 1;
        return nullptr;
    };
    // Compilation cache keys hash it: the device kind and GPU family.
    api.PJRT_TopologyDescription_Fingerprint =
        [](PJRT_TopologyDescription_Fingerprint_Args* args) -> PJRT_Error* {
        const PJRT_DeviceDescription* d = args->topology->description;
        args->fingerprint =
            std::hash<std::string>{}(d->kind + "/" + std::to_string(d->apple_gpu_family));
        return nullptr;
    };
    // Without these, a topology made apart from a client (jax's
    // get_topology_desc) calls a null pointer.
    api.PJRT_TopologyDescription_Create = [](PJRT_TopologyDescription_Create_Args*) -> PJRT_Error* {
        return error(PJRT_Error_Code_UNIMPLEMENTED,
                     "metal: a topology comes from the client, not from a name");
    };
    api.PJRT_TopologyDescription_Deserialize =
        [](PJRT_TopologyDescription_Deserialize_Args*) -> PJRT_Error* {
        return error(PJRT_Error_Code_UNIMPLEMENTED, "metal: topologies do not serialize");
    };
    api.PJRT_TopologyDescription_Serialize =
        [](PJRT_TopologyDescription_Serialize_Args*) -> PJRT_Error* {
        return error(PJRT_Error_Code_UNIMPLEMENTED, "metal: topologies do not serialize");
    };
    api.PJRT_TopologyDescription_Attributes =
        [](PJRT_TopologyDescription_Attributes_Args* args) -> PJRT_Error* {
        args->attributes = nullptr;
        args->num_attributes = 0;
        return nullptr;
    };

    api.PJRT_DeviceDescription_Id = [](PJRT_DeviceDescription_Id_Args* args) -> PJRT_Error* {
        args->id = 0;
        return nullptr;
    };
    api.PJRT_DeviceDescription_ProcessIndex =
        [](PJRT_DeviceDescription_ProcessIndex_Args* args) -> PJRT_Error* {
        args->process_index = 0;
        return nullptr;
    };
    api.PJRT_DeviceDescription_Attributes =
        [](PJRT_DeviceDescription_Attributes_Args* args) -> PJRT_Error* {
        args->attributes = args->device_description->attributes;
        args->num_attributes = 1;
        return nullptr;
    };
    api.PJRT_DeviceDescription_Kind = [](PJRT_DeviceDescription_Kind_Args* args) -> PJRT_Error* {
        args->device_kind = args->device_description->kind.data();
        args->device_kind_size = args->device_description->kind.size();
        return nullptr;
    };
    api.PJRT_DeviceDescription_DebugString =
        [](PJRT_DeviceDescription_DebugString_Args* args) -> PJRT_Error* {
        args->debug_string = args->device_description->debug_string.data();
        args->debug_string_size = args->device_description->debug_string.size();
        return nullptr;
    };
    api.PJRT_DeviceDescription_ToString =
        [](PJRT_DeviceDescription_ToString_Args* args) -> PJRT_Error* {
        args->to_string = args->device_description->to_string.data();
        args->to_string_size = args->device_description->to_string.size();
        return nullptr;
    };

    api.PJRT_Device_GetDescription = [](PJRT_Device_GetDescription_Args* args) -> PJRT_Error* {
        args->device_description = &args->device->description;
        return nullptr;
    };
    api.PJRT_Device_IsAddressable = [](PJRT_Device_IsAddressable_Args* args) -> PJRT_Error* {
        args->is_addressable = true;
        return nullptr;
    };
    api.PJRT_Device_LocalHardwareId = [](PJRT_Device_LocalHardwareId_Args* args) -> PJRT_Error* {
        args->local_hardware_id = 0;
        return nullptr;
    };
    api.PJRT_Device_AddressableMemories =
        [](PJRT_Device_AddressableMemories_Args* args) -> PJRT_Error* {
        args->memories = &args->device->memory_ptr;
        args->num_memories = 1;
        return nullptr;
    };
    api.PJRT_Device_DefaultMemory = [](PJRT_Device_DefaultMemory_Args* args) -> PJRT_Error* {
        args->memory = &args->device->memory;
        return nullptr;
    };
    api.PJRT_Device_MemoryStats = [](PJRT_Device_MemoryStats_Args* args) -> PJRT_Error* {
        MTL::Device* device = runtime().device();
        // Clears the outputs and every *_is_set flag the caller did not.
        std::memset(&args->bytes_in_use, 0,
                    args->struct_size - offsetof(PJRT_Device_MemoryStats_Args, bytes_in_use));
        args->bytes_in_use = (int64_t)device->currentAllocatedSize();
        args->bytes_limit = (int64_t)device->recommendedMaxWorkingSetSize();
        args->bytes_limit_is_set = true;
        return nullptr;
    };

    api.PJRT_Memory_Id = [](PJRT_Memory_Id_Args* args) -> PJRT_Error* {
        args->id = 0;
        return nullptr;
    };
    api.PJRT_Memory_Kind = [](PJRT_Memory_Kind_Args* args) -> PJRT_Error* {
        args->kind = kMemoryKind;
        args->kind_size = std::strlen(kMemoryKind);
        return nullptr;
    };
    api.PJRT_Memory_Kind_Id = [](PJRT_Memory_Kind_Id_Args* args) -> PJRT_Error* {
        args->kind_id = 0;
        return nullptr;
    };
    api.PJRT_Memory_DebugString = [](PJRT_Memory_DebugString_Args* args) -> PJRT_Error* {
        args->debug_string = kMemoryKind;
        args->debug_string_size = std::strlen(kMemoryKind);
        return nullptr;
    };
    api.PJRT_Memory_ToString = [](PJRT_Memory_ToString_Args* args) -> PJRT_Error* {
        args->to_string = kMemoryKind;
        args->to_string_size = std::strlen(kMemoryKind);
        return nullptr;
    };
    api.PJRT_Memory_AddressableByDevices =
        [](PJRT_Memory_AddressableByDevices_Args* args) -> PJRT_Error* {
        args->devices = &as_memory(args->memory)->device;
        args->num_devices = 1;
        return nullptr;
    };

    api.PJRT_Buffer_Destroy = [](PJRT_Buffer_Destroy_Args* args) -> PJRT_Error* {
        delete args->buffer;
        return nullptr;
    };
    api.PJRT_Buffer_ElementType = [](PJRT_Buffer_ElementType_Args* args) -> PJRT_Error* {
        args->type = args->buffer->type;
        return nullptr;
    };
    api.PJRT_Buffer_Dimensions = [](PJRT_Buffer_Dimensions_Args* args) -> PJRT_Error* {
        args->dims = args->buffer->dims.data();
        args->num_dims = args->buffer->dims.size();
        return nullptr;
    };
    api.PJRT_Buffer_UnpaddedDimensions =
        [](PJRT_Buffer_UnpaddedDimensions_Args* args) -> PJRT_Error* {
        args->unpadded_dims = args->buffer->dims.data();
        args->num_dims = args->buffer->dims.size();
        return nullptr;
    };
    api.PJRT_Buffer_DynamicDimensionIndices =
        [](PJRT_Buffer_DynamicDimensionIndices_Args* args) -> PJRT_Error* {
        args->dynamic_dim_indices = nullptr;
        args->num_dynamic_dims = 0;
        return nullptr;
    };
    api.PJRT_Buffer_GetMemoryLayout = [](PJRT_Buffer_GetMemoryLayout_Args* args) -> PJRT_Error* {
        args->layout = {};
        args->layout.struct_size = PJRT_Buffer_MemoryLayout_STRUCT_SIZE;
        args->layout.type = PJRT_Buffer_MemoryLayout_Type_Tiled;
        args->layout.tiled.struct_size = PJRT_Buffer_MemoryLayout_Tiled_STRUCT_SIZE;
        args->layout.tiled.minor_to_major = args->buffer->minor_to_major.data();
        args->layout.tiled.minor_to_major_size = args->buffer->minor_to_major.size();
        return nullptr;
    };
    api.PJRT_Buffer_OnDeviceSizeInBytes =
        [](PJRT_Buffer_OnDeviceSizeInBytes_Args* args) -> PJRT_Error* {
        args->on_device_size_in_bytes = byte_size(args->buffer);
        return nullptr;
    };
    api.PJRT_Buffer_Device = [](PJRT_Buffer_Device_Args* args) -> PJRT_Error* {
        args->device = args->buffer->device;
        return nullptr;
    };
    api.PJRT_Buffer_Memory = [](PJRT_Buffer_Memory_Args* args) -> PJRT_Error* {
        args->memory = &args->buffer->device->memory;
        return nullptr;
    };
    api.PJRT_Buffer_Delete = [](PJRT_Buffer_Delete_Args* args) -> PJRT_Error* {
        args->buffer->storage.reset();
        return nullptr;
    };
    api.PJRT_Buffer_IsDeleted = [](PJRT_Buffer_IsDeleted_Args* args) -> PJRT_Error* {
        args->is_deleted = !args->buffer->storage;
        return nullptr;
    };
    api.PJRT_Buffer_IsOnCpu = [](PJRT_Buffer_IsOnCpu_Args* args) -> PJRT_Error* {
        args->is_on_cpu = false;
        return nullptr;
    };
    api.PJRT_Buffer_ReadyEvent = [](PJRT_Buffer_ReadyEvent_Args* args) -> PJRT_Error* {
        args->event = new PJRT_Event{args->buffer->ready};
        return nullptr;
    };
    api.PJRT_Buffer_UnsafePointer = [](PJRT_Buffer_UnsafePointer_Args* args) -> PJRT_Error* {
        if (PJRT_Error* e = deleted(args->buffer)) return e;
        args->buffer_pointer = (uintptr_t)args->buffer->storage->contents();
        return nullptr;
    };
    api.PJRT_Buffer_OpaqueDeviceMemoryDataPointer =
        [](PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args* args) -> PJRT_Error* {
        if (PJRT_Error* e = deleted(args->buffer)) return e;
        args->device_memory_ptr = args->buffer->storage->handle();
        return nullptr;
    };
    api.PJRT_Buffer_ToHostBuffer = [](PJRT_Buffer_ToHostBuffer_Args* args) -> PJRT_Error* {
        PJRT_Buffer* src = args->src;
        if (PJRT_Error* e = deleted(src)) return e;
        size_t size = byte_size(src);
        if (!args->dst) {
            args->dst_size = size;
            return nullptr;
        }
        if (!is_row_major(args->host_layout, src->dims.size())) {
            return error(PJRT_Error_Code_UNIMPLEMENTED,
                         "metal: copies to the host are dense and row-major");
        }
        if (args->dst_size < size) {
            return error(PJRT_Error_Code_INVALID_ARGUMENT,
                         "metal: the host buffer holds " + std::to_string(args->dst_size) +
                             " bytes, the device buffer " + std::to_string(size));
        }
        if (PJRT_Error* e = wait_ready(src)) return e;
        std::memcpy(args->dst, src->storage->contents(), size);
        args->event = new PJRT_Event{Completion::done()};
        return nullptr;
    };
    api.PJRT_Buffer_CopyToDevice = [](PJRT_Buffer_CopyToDevice_Args* args) -> PJRT_Error* {
        return copy_buffer(args->buffer, args->dst_device, &args->dst_buffer);
    };
    api.PJRT_Buffer_CopyToMemory = [](PJRT_Buffer_CopyToMemory_Args* args) -> PJRT_Error* {
        return copy_buffer(args->buffer, as_memory(args->dst_memory)->device, &args->dst_buffer);
    };
    add_executable_api(api);
    return api;
}

}  // namespace

extern "C" __attribute__((visibility("default"))) const PJRT_Api* GetPjrtApi() {
    static const PJRT_Api api = make_api();
    return &api;
}
