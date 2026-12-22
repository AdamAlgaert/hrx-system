// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/gpu/umd/sparse_mapping_test.h"

#include <drm/amdgpu_drm.h>
#include <drm/drm.h>
#include <emmintrin.h>
#include <fcntl.h>
#include <linux/kfd_ioctl.h>
#include <linux/sync_file.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/utsname.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <span>
#include <thread>
#include <vector>

#include "gtest/gtest.h"
#include "libamdf/src/allocator.h"
#include "libamdf/src/gpu/umd/endpoint_profile.h"
#include "libamdf/src/gpu/umd/kfd/buffer.h"
#include "libamdf/src/gpu/umd/kfd/device.h"
#include "libamdf/src/gpu/umd/user_queue.h"
#include "libamdf/src/platform/endpoint.h"
#include "libamdf/src/platform/instance.h"
#include "libamdf/src/wait.h"

namespace amdf::testing {

namespace {
// Minimal resident AQL fill kernel and arguments used by compute-mode tests.
static const uint32_t kBlitGfx12Bytes[] = {
    0xbe820075u, 0xb8020040u, 0xf4002100u, 0xf8000018u, 0x4a000002u,
    0x7e020290u, 0xf4004200u, 0xf8000040u, 0xf4002080u, 0xf8000010u,
    0xf4004300u, 0xf8000000u, 0xf4006400u, 0xf8000020u, 0x8b00ff73u,
    0x0000ffffu, 0xbf870101u, 0xd72c0002u, 0x02020300u, 0xd72d0003u,
    0x02020300u, 0x85019073u, 0xbe860080u, 0xbfc70000u, 0xbf000605u,
    0xbe850081u, 0x98050605u, 0xbe980090u, 0xbe870006u, 0xbf0a0901u,
    0xbf870009u, 0xbfa1019au, 0x96991201u, 0x961a1301u, 0xbf88fffeu,
    0x80191a19u, 0x961a1207u, 0xbf88fffeu, 0x801a1a19u, 0x96991601u,
    0x961b1701u, 0xbf88fffeu, 0x80191b19u, 0x961b1607u, 0xbf88fffeu,
    0x801b1b19u, 0x961c1201u, 0x961d1601u, 0xbe9e0000u, 0xbe9f0006u,
    0xbf0a081eu, 0xbf870009u, 0xbfa10180u, 0x9699101eu, 0x9620111eu,
    0xbf88fffeu, 0x80192019u, 0x9620101fu, 0xbf88fffeu, 0x80192019u,
    0x96a0141eu, 0x9621151eu, 0xbf88fffeu, 0x80202120u, 0x9621141fu,
    0xbf88fffeu, 0x80202120u, 0x9621101eu, 0xbf88fffeu, 0x8021211cu,
    0x8222191au, 0x9619141eu, 0xbf88fffeu, 0x8023191du, 0x8220201bu,
    0xbea4017eu, 0x7e000302u, 0x7e020303u, 0xd4510026u, 0x02000500u,
    0xbf870001u, 0xbea62126u, 0xbfa10169u, 0x7e080202u, 0x7e0a0203u,
    0xbe990080u, 0xbf870002u, 0xd7012604u, 0x02020104u, 0xbf870101u,
    0xbf88f1feu, 0xd5212605u, 0x009a0305u, 0xbf870091u, 0xd4560026u,
    0x02003104u, 0xbea62126u, 0xbfa10160u, 0x7e0a0223u, 0x7e0c0220u,
    0xbf018005u, 0xbf870002u, 0xd7002805u, 0x02020105u, 0xbf870101u,
    0xbf88f1ffu, 0xd5202806u, 0x00a20306u, 0xbfa1001fu, 0x7e0e0221u,
    0x7e100222u, 0x7e12020du, 0xd700280au, 0x02020a0eu, 0x7e0a020fu,
    0xd7002a07u, 0x02020107u, 0xbf870182u, 0xbf88f1ffu, 0xd520280bu,
    0x00a20d05u, 0xbf870002u, 0xd5202805u, 0x00aa0308u, 0xd7002806u,
    0x02020e0cu, 0xbf870101u, 0xbf88f1ffu, 0xd5202807u, 0x00a20b09u,
    0xbfc10000u, 0xee05c07cu, 0x0000000cu, 0x00000006u, 0xbfc00000u,
    0xbfc70000u, 0xee07407cu, 0x06000000u, 0x0000000au, 0xbfa00136u,
    0xd7002808u, 0x02020a0eu, 0x7e0a020fu, 0x7e180204u, 0xbf870001u,
    0x7e1a030cu, 0x7e1c030cu, 0x7e1e030cu, 0xbf88f1ffu, 0xd5202809u,
    0x00a20d05u, 0xbfc70000u, 0xee07407cu, 0x06000000u, 0x00000008u,
    0xbfa00126u, 0x360a0888u, 0xbf870091u, 0xd4450028u, 0x02010105u,
    0xbea82128u, 0xbfa10039u, 0xbf88fffeu, 0x7e0c0223u, 0x7e0e0220u,
    0xbf018005u, 0xbf870002u, 0xd7002a06u, 0x02020106u, 0xbf870101u,
    0xbf88f1ffu, 0xd5202a07u, 0x00aa0307u, 0xbfa1001fu, 0x7e100221u,
    0x7e120222u, 0x7e14020du, 0xd7002a06u, 0x02020c0eu, 0x7e16020fu,
    0xd7002c08u, 0x02020108u, 0xbf870182u, 0xbf88f1ffu, 0xd5202a07u,
    0x00aa0f0bu, 0xbf870002u, 0xd5202a09u, 0x00b20309u, 0xd7002a08u,
    0x0202100cu, 0xbf870101u, 0xbf88f1ffu, 0xd5202a09u, 0x00aa130au,
    0xbfc10000u, 0xee05407cu, 0x00000008u, 0x00000008u, 0xbfc00000u,
    0xbfc70000u, 0xee06c07cu, 0x04000000u, 0x00000006u, 0xbfa0000eu,
    0xd7002a06u, 0x02020c0eu, 0x7e10020fu, 0x7e140204u, 0xbf870001u,
    0x7e16030au, 0xbf870203u, 0xbf88f1ffu, 0xd5202a07u, 0x00aa0f08u,
    0xbfc70000u, 0xee06c07cu, 0x05000000u, 0x00000006u, 0xbf88fffeu,
    0xbefe0128u, 0x360c0884u, 0xbf870091u, 0xd4450028u, 0x02010106u,
    0xbea82128u, 0xbfa1003eu, 0xd7002a05u, 0x02020b00u, 0x7e0c0223u,
    0x7e0e0280u, 0x7e100220u, 0xbf018005u, 0xbf870203u, 0xd7002c06u,
    0x02020b06u, 0xbf870003u, 0xbf88f1ffu, 0xd5202a07u, 0x00aa0f01u,
    0xbf800003u, 0xd5202a08u, 0x00b20f08u, 0xbfa10021u, 0x7e120221u,
    0x7e140222u, 0x7e16020du, 0xd7002a06u, 0x02020c0eu, 0x7e18020fu,
    0xd7002c05u, 0x02020b09u, 0xbf870182u, 0xbf88f1ffu, 0xd5202a08u,
    0x00aa110cu, 0xbf870002u, 0xd5202a09u, 0x00b20f0au, 0xd7002a0au,
    0x02020a0cu, 0xbf870003u, 0x7e0e0308u, 0xbf870182u, 0xbf88f1ffu,
    0xd5202a0bu, 0x00aa130bu, 0xbfc10000u, 0xee05007cu, 0x00000005u,
    0x0000000au, 0xbfc00000u, 0xbfc70000u, 0xee06807cu, 0x02800000u,
    0x00000006u, 0xbfa0000cu, 0xd7002a06u, 0x02020c0eu, 0x7e0a020fu,
    0x7e120204u, 0xbf870182u, 0xbf88f1ffu, 0xd5202a07u, 0x00aa1105u,
    0xbfc70000u, 0xee06807cu, 0x04800000u, 0x00000006u, 0xbf88fffeu,
    0xbefe0128u, 0x360a0882u, 0xbf870091u, 0xd4450028u, 0x02010105u,
    0xbea82128u, 0xbfa1003fu, 0x360c088cu, 0x7e0e0280u, 0x7e100223u,
    0x7e120220u, 0xbf018005u, 0xbf870004u, 0xd7002a06u, 0x02020d00u,
    0xbf870201u, 0xbf88f1ffu, 0xd5202a07u, 0x00aa0f01u, 0xbf870004u,
    0xd7002a08u, 0x02020d08u, 0xbf800003u, 0xbf88f1ffu, 0xd5202a09u,
    0x00aa0f09u, 0xbfa1001fu, 0x7e140221u, 0x7e160222u, 0x7e18020du,
    0xd7002a08u, 0x0202100eu, 0x7e1a020fu, 0xd7002c06u, 0x02020d0au,
    0xbf870182u, 0xbf88f1ffu, 0xd5202a09u, 0x00aa130du, 0xbf870002u,
    0xd5202a07u, 0x00b20f0bu, 0xd7002a06u, 0x02020c0cu, 0xbf870101u,
    0xbf88f1ffu, 0xd5202a07u, 0x00aa0f0cu, 0xbfc10000u, 0xee04807cu,
    0x00000006u, 0x00000006u, 0xbfc00000u, 0xbfc70000u, 0xee06407cu,
    0x03000000u, 0x00000008u, 0xbfa0000cu, 0xd7002a06u, 0x0202100eu,
    0x7e0e020fu, 0x7e100204u, 0xbf870182u, 0xbf88f1ffu, 0xd5202a07u,
    0x00aa1307u, 0xbfc70000u, 0xee06407cu, 0x04000000u, 0x00000006u,
    0xbf88fffeu, 0xbefe0128u, 0x360c0881u, 0xbf870091u, 0xd4450028u,
    0x02010106u, 0xbea82128u, 0xbfa10042u, 0x3608088eu, 0x7e0c0280u,
    0x7e0e0223u, 0x7e100220u, 0xbf018005u, 0xbf870004u, 0xd7002a04u,
    0x02020900u, 0xbf870201u, 0xbf88f1ffu, 0xd5202a06u, 0x00aa0d01u,
    0xbf870004u, 0xd7002a07u, 0x02020907u, 0xbf800003u, 0xbf88f1ffu,
    0xd5202a08u, 0x00aa0d08u, 0xbfa1001fu, 0x7e0a0221u, 0x7e120222u,
    0x7e14020du, 0xd7002a0cu, 0x02020e0eu, 0x7e0e020fu, 0xd7002c04u,
    0x02020905u, 0xbf870182u, 0xbf88f1ffu, 0xd5202a0du, 0x00aa1107u,
    0xbf870002u, 0xd5202a05u, 0x00b20d09u, 0xd7002a04u, 0x0202080cu,
    0xbf870101u, 0xbf88f1ffu, 0xd5202a05u, 0x00aa0b0au, 0xbfc10000u,
    0xee04007cu, 0x00000004u, 0x00000004u, 0xbfc00000u, 0xbfc70000u,
    0xee06007cu, 0x02000000u, 0x0000000cu, 0xbfa0000fu, 0x30080a83u,
    0xd7002a06u, 0x02020e0eu, 0x7e0a020fu, 0x7e120204u, 0xbf870182u,
    0xbf88f1ffu, 0xd5202a07u, 0x00aa1105u, 0xbf870002u, 0x32081304u,
    0xbfc70000u, 0xee06007cu, 0x02000000u, 0x00000006u, 0xbf88fffeu,
    0xbefe0128u, 0xbfa00010u, 0x86199f0bu, 0x80010b01u, 0xbf88fffeu,
    0x82071907u, 0xbfa0fe63u, 0xbfc10000u, 0xbfb00000u, 0x86199f0au,
    0x801e0a1eu, 0xbf88fffeu, 0x821f191fu, 0xbefe0124u, 0xbfa0fe70u,
    0xbf88fffeu, 0x8dfe7e26u, 0xbfa2fed7u, 0xbefe0126u, 0x7e0802ffu,
    0x00040000u, 0x7e0a0280u, 0xbf870002u, 0xd7002600u, 0x02020900u,
    0xbf870101u, 0xbf88f1ffu, 0xd5202601u, 0x009a0b01u, 0xbfa0fe7du,
};
struct BlitArguments {
  uint64_t source;
  uint64_t target;
  uint64_t length;
  uint32_t pattern;
  uint32_t fill;
  uint64_t source_row_stride;
  uint64_t source_slice_stride;
  uint64_t target_row_stride;
  uint64_t target_slice_stride;
  uint32_t row_count;
  uint32_t slice_count;
  uint32_t groups_y;
  uint32_t groups_z;
};
static_assert(sizeof(BlitArguments) == 80, "blit ABI");
}  // namespace
namespace {

// A failed native transition may retain accepted GPU work. Stop this test
// process instead of guessing which backing is safe to release. Success takes
// the complete, checked release path below; process exit is not its oracle.
void Require(bool condition, const char* operation) {
  if (condition) {
    return;
  }
  ADD_FAILURE() << operation << ": errno=" << errno;
  std::abort();
}

void RequireStatus(amdf_status_t status, const char* operation) {
  if (amdf_status_is_ok(status)) {
    return;
  }
  ADD_FAILURE() << operation << ": domain=" << amdf_status_domain(status)
                << " code=" << amdf_status_code(status);
  std::abort();
}

class KfdSparseMappingBackend final : public SparseMappingBackend {
 public:
  void SetComputeAql(bool compute) { compute_ = compute; }
  explicit KfdSparseMappingBackend(amdf_native_lifetime_t lifetime)
      : lifetime_(lifetime) {}

  bool Prepare() {
    const amdf_status_t status = amdf_gpu_umd_instance_prepare(
        &instance_, lifetime_, amdf_allocator_system());
    if (status == amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED)) {
      RequireStatus(amdf_gpu_umd_instance_destroy(instance_),
                    "release unsupported KFD instance");
      instance_ = nullptr;
      return false;
    }
    RequireStatus(status, "prepare KFD instance");
    RequireStatus(
        amdf_platform_instance_create(amdf_allocator_system(), &platform_),
        "create platform");
    uint32_t count = 0;
    RequireStatus(
        amdf_platform_endpoint_enumerate(platform_, 0, nullptr, &count),
        "count endpoints");
    std::vector<amdf_endpoint_summary_t> endpoints(count);
    RequireStatus(amdf_platform_endpoint_enumerate(platform_, count,
                                                   endpoints.data(), &count),
                  "enumerate endpoints");
    for (const auto& summary : endpoints) {
      if (summary.engine_kind != AMDF_ENGINE_KIND_GPU) {
        continue;
      }
      amdf_endpoint_info_t info = {};
      RequireStatus(amdf_platform_endpoint_open(platform_, &summary.id,
                                                &endpoint_, &info),
                    "open GPU endpoint");
      amdf_gpu_endpoint_profile_t* profile = nullptr;
      RequireStatus(amdf_gpu_umd_create_endpoint_profile(
                        endpoint_, amdf_allocator_system(), &profile),
                    "query GPU profile");
      for (uint32_t i = 0; i < profile->queue_family_count; ++i) {
        const auto& candidate = profile->queue_families[i];
        const bool user = (candidate.publication_modes &
                           AMDF_QUEUE_PUBLICATION_MODE_USER) != 0;
        const bool sdma =
            candidate.command_type == AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA &&
            (candidate.roles & AMDF_QUEUE_ROLE_TRANSFER);
        const bool aql =
            candidate.command_type == AMDF_QUEUE_COMMAND_TYPE_GPU_AQL &&
            (candidate.roles & AMDF_QUEUE_ROLE_COMPUTE);
        if (user && (compute_ ? aql : sdma)) {
          queue_family_ = candidate;
          break;
        }
      }
      amdf_free(amdf_allocator_system(), profile);
      if (queue_family_.command_type != 0) {
        std::fprintf(stderr, "endpoint=%s lifetime=%u\n", summary.name,
                     lifetime_);
        break;
      }
      RequireStatus(amdf_platform_endpoint_close(endpoint_), "close endpoint");
      endpoint_ = nullptr;
    }
    if (!endpoint_) {
      RequireStatus(amdf_platform_instance_destroy(platform_),
                    "release platform without a native SDMA user queue");
      platform_ = nullptr;
      RequireStatus(amdf_gpu_umd_instance_destroy(instance_),
                    "release unused KFD instance");
      instance_ = nullptr;
      return false;
    }
    return true;
  }

  void Initialize(uint32_t backing_count, uint64_t reservation_byte_length,
                  uint64_t payload_byte_length) override {
    struct utsname kernel = {};
    Require(uname(&kernel) == 0, "query kernel identity");
    ::testing::Test::RecordProperty("kernel_release", kernel.release);
    ::testing::Test::RecordProperty("native_lifetime", lifetime_);

    amdf_platform_instance_lock_native(platform_);
    amdf_gpu_umd_device_result_t result = {};
    RequireStatus(amdf_gpu_umd_device_create(instance_, endpoint_,
                                             amdf_allocator_system(), lifetime_,
                                             &device_, &result),
                  "create KFD device");
    amdf_platform_instance_unlock_native(platform_);
    std::fprintf(
        stderr, "native_gpu=%u gc=%u.%u.%u sdma=%u.%u.%u kernel=%s\n",
        device_->topology.gpu_id, device_->topology.gc_ip.major,
        device_->topology.gc_ip.minor, device_->topology.gc_ip.revision,
        device_->topology.sdma.ip.major, device_->topology.sdma.ip.minor,
        device_->topology.sdma.ip.revision, kernel.release);
    format_features = queue_family_.format_features;
    reservation_byte_length_ = reservation_byte_length;
    for (auto& address : reservation_addresses) {
      void* pointer = mmap(nullptr, reservation_byte_length_, PROT_NONE,
                           MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
      Require(pointer != MAP_FAILED, "reserve sparse VA");
      address = reinterpret_cast<uintptr_t>(pointer);
      Require(address >= device_->topology.virtual_address.begin &&
                  address + reservation_byte_length_ <=
                      device_->topology.virtual_address.end,
              "reservation within native GPU address envelope");
    }

    const bool local = (device_->topology.memory_features &
                        AMDF_GPU_DEVICE_FEATURE_LOCAL_MEMORY) != 0;
    backing_.resize(backing_count);
    backing_addresses.resize(backing_count);
    for (uint32_t i = 0; i < backing_count; ++i) {
      const auto buffer =
          Allocate(backing_byte_length,
                   (local && !force_backing_gtt) ? KFD_IOC_ALLOC_MEM_FLAGS_VRAM
                                                 : KFD_IOC_ALLOC_MEM_FLAGS_GTT,
                   AMDF_GPU_KFD_BUFFER_HOST_ACCESS_NONE, &backing_[i]);
      backing_addresses[i] = buffer.device_address;
    }
    std::fprintf(stderr, "stage: backing allocated\n");
    const uint64_t stride = (payload_byte_length + device_->page_size - 1) &
                            ~(uint64_t{device_->page_size} - 1);
    const uint64_t transport_byte_length = 3 * stride + 2 * device_->page_size;
    const auto transport =
        Allocate(transport_byte_length,
                 KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,
                 AMDF_GPU_KFD_BUFFER_HOST_ACCESS_MAPPED, &transport_);
    upload = static_cast<uint32_t*>(transport.host_pointer);
    readback = reinterpret_cast<uint32_t*>(
        static_cast<uint8_t*>(transport.host_pointer) + stride);
    capture = reinterpret_cast<uint32_t*>(
        static_cast<uint8_t*>(transport.host_pointer) + 2 * stride);
    upload_address = transport.device_address;
    readback_address = transport.device_address + stride;
    capture_address = transport.device_address + 2 * stride;
    completion_address = transport.device_address + 3 * stride;
    completion_ = reinterpret_cast<uint32_t*>(
        static_cast<uint8_t*>(transport.host_pointer) + 3 * stride);
    *completion_ = 0;
    nop_address_ = completion_address + device_->page_size;
    std::memset(static_cast<uint8_t*>(transport.host_pointer) + 3 * stride +
                    device_->page_size,
                0, device_->page_size);

    // One import per retained native allocation. KFD continues owning each
    // original allocation and its eviction/restore participation throughout.
    bo_entries_.reserve(backing_.size() + 1);
    for (auto* buffer : backing_) {
      bo_entries_.push_back({Import(buffer), 0});
    }
    bo_entries_.push_back({Import(transport_), 0});
    std::fprintf(stderr, "stage: transport allocated\n");

    drm_amdgpu_info query = {};
    query.return_pointer = reinterpret_cast<uintptr_t>(&ip_);
    query.return_size = sizeof(ip_);
    query.query = AMDGPU_INFO_HW_IP_INFO;
    query.query_hw_ip.type = AMDGPU_HW_IP_DMA;
    Ioctl(DRM_IOCTL_AMDGPU_INFO, &query, "query native DMA IB limits");
    Require(ip_.available_rings && ip_.ib_size_alignment &&
                ip_.ib_size_alignment <= device_->page_size &&
                ip_.ib_size_alignment % 4 == 0,
            "native NOP IB format");
    ring_ = static_cast<uint32_t>(__builtin_ctz(ip_.available_rings));
    drm_amdgpu_ctx context = {};
    context.in.op = AMDGPU_CTX_OP_ALLOC_CTX;
    context.in.priority = AMDGPU_CTX_PRIORITY_NORMAL;
    Ioctl(DRM_IOCTL_AMDGPU_CTX, &context, "create mapping-publication context");
    context_ = context.out.alloc.ctx_id;

    amdf_gpu_umd_user_queue_create_info_t create = {
        .command_type = queue_family_.command_type,
        .format_version = queue_family_.format_version,
        .priority = AMDF_QUEUE_PRIORITY_NORMAL,
        .producer_mode = AMDF_QUEUE_PRODUCER_MODE_SINGLE,
        .required_capabilities = AMDF_USER_QUEUE_CAPABILITY_HOST_PRODUCER,
        .roles = queue_family_.roles,
        .ring_byte_length =
            compute_ ? 16384 : queue_family_.minimum_ring_byte_length,
    };
    amdf_gpu_umd_user_queue_result_t queue_result = {};
    RequireStatus(amdf_gpu_umd_user_queue_create(device_, &create, &queue_,
                                                 &queue_result),
                  "create persistent user queue");
    RequireStatus(amdf_gpu_umd_user_queue_map(queue_, nullptr, &queue_mapping_,
                                              &queue_view_),
                  "map persistent user queue");
    ring_byte_length_ = queue_result.ring_byte_length;
    command_byte_capacity = ring_byte_length_ - 32;
    Require(queue_view_.index_bits == 64 && queue_view_.doorbell_bits == 64,
            "native producer word widths");
    std::fprintf(stderr, "stage: queue mapped compute=%d\n", compute_ ? 1 : 0);
    if (compute_) {
      const uint64_t code_offset = 256;
      const uint64_t code_byte_length =
          (code_offset + sizeof(kBlitGfx12Bytes) + device_->page_size - 1) &
          ~(uint64_t{device_->page_size} - 1);
      const amdf_gpu_kfd_buffer_result_t code_result = Allocate(
          code_byte_length,
          KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
              KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE,
          AMDF_GPU_KFD_BUFFER_HOST_ACCESS_MAPPED, &code_);
      std::fprintf(stderr, "stage: code allocated\n");
      code_address_ = code_result.device_address;
      uint8_t* code = static_cast<uint8_t*>(code_result.host_pointer);
      std::memset(code, 0, code_byte_length);
      const auto store32 = [](uint8_t* p, uint32_t v) {
        std::memcpy(p, &v, sizeof(v));
      };
      const auto store64 = [](uint8_t* p, uint64_t v) {
        std::memcpy(p, &v, sizeof(v));
      };
      store32(code + 8, sizeof(BlitArguments));
      store64(code + 16, code_offset);
      store32(code + 44, 0u);
      store32(code + 48, 0xe00f0001u);
      store32(code + 52, 0x384u);
      const uint16_t code_properties = 0x408u;
      std::memcpy(code + 56, &code_properties, sizeof(code_properties));
      std::memcpy(code + code_offset, kBlitGfx12Bytes, sizeof(kBlitGfx12Bytes));
      kernel_object_ = code_address_;
      _mm_mfence();
      const amdf_gpu_kfd_buffer_result_t signal_result = Allocate(
          device_->page_size,
          KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,
          AMDF_GPU_KFD_BUFFER_HOST_ACCESS_MAPPED, &signal_);
      std::fprintf(stderr, "stage: signal allocated\n");
      signal_address_ = signal_result.device_address;
      signal_host_ =
          static_cast<volatile uint64_t*>(signal_result.host_pointer);
      std::memset(signal_result.host_pointer, 0, device_->page_size);
      signal_host_[0] = 1;  // AMD_SIGNAL_KIND_USER
      signal_host_[1] = 1;  // decremented to zero on completion
      _mm_mfence();
    }
    std::fprintf(stderr,
                 "prepared: reservations=2 reservation_bytes=%" PRIu64
                 " slabs=%u slab_bytes=%" PRIu64 " payload_bytes=%" PRIu64
                 " placement=%s\n",
                 reservation_byte_length_, backing_count, kSparseSlabByteLength,
                 payload_byte_length, local ? "VRAM" : "GTT");
  }

  void Attach(std::span<const SparseMapping> mappings) override {
    std::vector<drm_amdgpu_bo_list_entry> sources;
    sources.reserve(mappings.size() + 1);
    sources.push_back(bo_entries_.back());
    for (const auto& mapping : mappings) {
      sources.push_back(bo_entries_[mapping.backing]);
    }
    amdf_gpu_kfd_device_lock_memory(device_, AMDF_GPU_KFD_MEMORY_PRIORITY_MAP);
    for (const auto& mapping : mappings) {
      Update(AMDGPU_VA_OP_REPLACE, bo_entries_[mapping.backing].bo_handle,
             reservation_addresses[mapping.reservation] + mapping.byte_offset,
             kSparseSlabByteLength);
    }
    PublishMappings(sources);
    amdf_gpu_kfd_device_unlock_memory(device_);
  }

  void Detach(std::span<const SparseMapping> mappings) override {
    amdf_gpu_kfd_device_lock_memory(device_, AMDF_GPU_KFD_MEMORY_PRIORITY_MAP);
    for (const auto& mapping : mappings) {
      Update(AMDGPU_VA_OP_CLEAR, 0,
             reservation_addresses[mapping.reservation] + mapping.byte_offset,
             kSparseSlabByteLength);
    }
    // Removal needs no old source handles or reconstruction of the installed
    // mapping set. Only the publication command's own transport is submitted.
    PublishMappings(std::span(&bo_entries_.back(), 1));
    amdf_gpu_kfd_device_unlock_memory(device_);
  }

  void Execute(std::span<const uint32_t> words,
               uint32_t completion_value) override {
    Require(words.size_bytes() < ring_byte_length_, "command stream fits ring");
    auto* ring = reinterpret_cast<uint8_t*>(queue_view_.ring_address);
    const uint64_t position = frontier_ & (ring_byte_length_ - 1);
    const uint64_t tail = ring_byte_length_ - position;
    const uint64_t first = std::min<uint64_t>(tail, words.size_bytes());
    std::memcpy(ring + position, words.data(), first);
    if (first != words.size_bytes()) {
      std::memcpy(ring, reinterpret_cast<const uint8_t*>(words.data()) + first,
                  words.size_bytes() - first);
    }
    frontier_ += words.size_bytes();
    __atomic_store_n(
        reinterpret_cast<uint64_t*>(queue_view_.write_index_address), frontier_,
        __ATOMIC_RELEASE);
    // Publish command and index stores before the write-only MMIO notification.
    _mm_sfence();
    __atomic_store_n(reinterpret_cast<uint64_t*>(queue_view_.doorbell_address),
                     frontier_, __ATOMIC_RELEASE);
    const auto completion_deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (__atomic_load_n(completion_, __ATOMIC_ACQUIRE) != completion_value) {
      Require(std::chrono::steady_clock::now() < completion_deadline,
              "timed out observing sparse mapping copy completion");
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    amdf_wait_deadline_t deadline = {};
    RequireStatus(
        amdf_wait_deadline_initialize(10'000'000'000, 50'000, &deadline),
        "initialize queue retirement deadline");
    RequireStatus(
        amdf_gpu_umd_user_queue_wait_consumed(queue_, frontier_, &deadline),
        "retire submitted SDMA ring storage");
  }

  void BlitFill(uint64_t target, uint64_t length, uint32_t pattern,
                uint32_t epoch, bool wait_completion = true) {
    Require(compute_, "compute queue required");
    auto* args = static_cast<BlitArguments*>(static_cast<void*>(upload));
    const uint32_t groups = (uint32_t)((length + 1023) / 1024);
    *args = BlitArguments{
        .source = 0,
        .target = target,
        .length = length,
        .pattern = pattern,
        .fill = 1,
        .source_row_stride = 0,
        .source_slice_stride = 0,
        .target_row_stride = 0,
        .target_slice_stride = 0,
        .row_count = 1,
        .slice_count = 1,
        .groups_y = 1,
        .groups_z = 1,
    };
    signal_host_[1] = 1;
    _mm_mfence();
    const uint64_t capacity = ring_byte_length_ / 64;
    const uint64_t position = compute_packets_ & (capacity - 1);
    uint32_t packet[16] = {0};
    packet[0] = 2u | (1u << 16) | (1u << 8) | (2u << 9) | (1u << 11);
    packet[1] = 64u | (1u << 16);
    packet[2] = 1u;
    packet[3] = groups * 64u;
    packet[4] = 1u;
    packet[5] = 1u;
    packet[6] = 0u;
    packet[7] = 0u;
    packet[8] = (uint32_t)kernel_object_;
    packet[9] = (uint32_t)(kernel_object_ >> 32);
    packet[10] = (uint32_t)upload_address;
    packet[11] = (uint32_t)(upload_address >> 32);
    packet[12] = 0u;
    packet[13] = 0u;
    packet[14] = (uint32_t)signal_address_;
    packet[15] = (uint32_t)(signal_address_ >> 32);
    uint8_t* ring = reinterpret_cast<uint8_t*>(queue_view_.ring_address);
    uint32_t* slot = reinterpret_cast<uint32_t*>(ring + position * 64);
    std::memcpy(slot + 1, packet + 1, 15 * sizeof(uint32_t));
    _mm_sfence();
    __atomic_store_n(&slot[0], packet[0], __ATOMIC_RELEASE);
    ++compute_packets_;
    __atomic_store_n(
        reinterpret_cast<uint64_t*>(queue_view_.write_index_address),
        compute_packets_, __ATOMIC_RELEASE);
    _mm_sfence();
    __atomic_store_n(reinterpret_cast<uint64_t*>(queue_view_.doorbell_address),
                     compute_packets_ - 1, __ATOMIC_RELEASE);
    if (wait_completion) {
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(10);
      while (__atomic_load_n(&signal_host_[1], __ATOMIC_ACQUIRE) != 0) {
        Require(std::chrono::steady_clock::now() < deadline,
                "timed out waiting for AQL completion signal");
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      }
    }
    (void)epoch;
  }

  void BlitFillMany(uint64_t target, uint64_t length, uint32_t pattern,
                    uint32_t count) {
    Require(compute_, "compute queue required");
    auto* args = static_cast<BlitArguments*>(static_cast<void*>(upload));
    const uint32_t groups = (uint32_t)((length + 1023) / 1024);
    *args = BlitArguments{
        .source = 0,
        .target = target,
        .length = length,
        .pattern = pattern,
        .fill = 1,
        .row_count = 10000,
        .slice_count = 1,
        .groups_y = 1,
        .groups_z = 1,
    };
    signal_host_[1] = count;
    _mm_mfence();
    const uint64_t capacity = ring_byte_length_ / 64;
    Require(count <= capacity &&
                (compute_packets_ & (capacity - 1)) + count <= capacity,
            "AQL ring capacity for batch");
    uint8_t* ring = reinterpret_cast<uint8_t*>(queue_view_.ring_address);
    uint32_t packet[16] = {0};
    packet[0] = 2u | (1u << 16) | (1u << 8) | (2u << 9) | (1u << 11);
    packet[1] = 64u | (1u << 16);
    packet[2] = 1u;
    packet[3] = groups * 64u;
    packet[4] = 1u;
    packet[5] = 1u;
    packet[8] = (uint32_t)kernel_object_;
    packet[9] = (uint32_t)(kernel_object_ >> 32);
    packet[10] = (uint32_t)upload_address;
    packet[11] = (uint32_t)(upload_address >> 32);
    packet[14] = (uint32_t)signal_address_;
    packet[15] = (uint32_t)(signal_address_ >> 32);
    const uint64_t first = compute_packets_;
    __atomic_store_n(
        reinterpret_cast<uint64_t*>(queue_view_.write_index_address),
        first + count, __ATOMIC_RELEASE);
    for (uint32_t i = 0; i < count; ++i) {
      const uint64_t slot_index = (first + i) & (capacity - 1);
      uint32_t* slot = reinterpret_cast<uint32_t*>(ring + slot_index * 64);
      std::memcpy(slot + 1, packet + 1, 15 * sizeof(uint32_t));
      __atomic_store_n(&slot[0], packet[0], __ATOMIC_RELEASE);
    }
    compute_packets_ = first + count;
    _mm_sfence();
    __atomic_store_n(reinterpret_cast<uint64_t*>(queue_view_.doorbell_address),
                     compute_packets_ - 1, __ATOMIC_RELEASE);
  }

  void WaitSignal() {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (__atomic_load_n(&signal_host_[1], __ATOMIC_ACQUIRE) != 0) {
      Require(std::chrono::steady_clock::now() < deadline,
              "timed out waiting for AQL batch completion signal");
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }

  void Release() override {
    // Clear the complete reservations, including holes, without enumerating
    // their installed mappings. Completion precedes backing release while the
    // same queue is alive; queue teardown cannot supply this guarantee.
    amdf_gpu_kfd_device_lock_memory(device_, AMDF_GPU_KFD_MEMORY_PRIORITY_MAP);
    for (uint64_t address : reservation_addresses) {
      Update(AMDGPU_VA_OP_CLEAR, 0, address, reservation_byte_length_);
    }
    PublishMappings(std::span(&bo_entries_.back(), 1));
    amdf_gpu_kfd_device_unlock_memory(device_);
    for (size_t i = 0; i < backing_.size(); ++i) {
      drm_gem_close release = {
          .handle = bo_entries_[i].bo_handle,
      };
      Ioctl(DRM_IOCTL_GEM_CLOSE, &release, "close retained slab GEM handle");
      RequireStatus(amdf_gpu_kfd_buffer_destroy(backing_[i]),
                    "release retained slab");
    }
    RequireStatus(amdf_gpu_umd_user_queue_mapping_destroy(queue_mapping_),
                  "release queue mapping");
    RequireStatus(amdf_gpu_umd_user_queue_destroy(queue_),
                  "release persistent queue");
    drm_amdgpu_ctx context = {};
    context.in.op = AMDGPU_CTX_OP_FREE_CTX;
    context.in.ctx_id = context_;
    Ioctl(DRM_IOCTL_AMDGPU_CTX, &context,
          "release mapping-publication context");
    drm_gem_close release = {
        .handle = bo_entries_.back().bo_handle,
    };
    Ioctl(DRM_IOCTL_GEM_CLOSE, &release, "close transport GEM handle");
    if (signal_) {
      RequireStatus(amdf_gpu_kfd_buffer_destroy(signal_),
                    "release AQL completion signal");
    }
    if (code_) {
      RequireStatus(amdf_gpu_kfd_buffer_destroy(code_),
                    "release AQL code buffer");
    }
    RequireStatus(amdf_gpu_kfd_buffer_destroy(transport_), "release transport");
    for (uint64_t address : reservation_addresses) {
      Require(munmap(reinterpret_cast<void*>(address),
                     reservation_byte_length_) == 0,
              "release sparse reservation");
    }
    RequireStatus(amdf_gpu_umd_device_destroy(device_),
                  "destroy native device");
    RequireStatus(amdf_gpu_umd_instance_destroy(instance_),
                  "destroy native instance");
    RequireStatus(amdf_platform_endpoint_close(endpoint_), "close endpoint");
    RequireStatus(amdf_platform_instance_destroy(platform_),
                  "destroy platform");
    std::fprintf(stderr, "checked final detach and native release complete\n");
  }

  // Applies one partial range clear through the same delayed publication path.
  void ClearRange(uint64_t address, uint64_t byte_length) {
    amdf_gpu_kfd_device_lock_memory(device_, AMDF_GPU_KFD_MEMORY_PRIORITY_MAP);
    Update(AMDGPU_VA_OP_CLEAR, 0, address, byte_length);
    // Match the runtime's clear publication list, which includes the prior
    // source handles as well as the publication transport.
    PublishMappings(std::span(bo_entries_.data(), bo_entries_.size()));
    amdf_gpu_kfd_device_unlock_memory(device_);
  }

  void SetBackingByteLength(uint64_t byte_length) {
    backing_byte_length = byte_length;
  }

  void ForceBackingGtt(bool force) { force_backing_gtt = force; }

  struct MappingUpdate {
    uint32_t backing;
    uint64_t address;
    uint64_t source_offset;
    uint64_t byte_length;
  };

  void ReplaceMappings(std::span<const MappingUpdate> updates) {
    std::vector<drm_amdgpu_bo_list_entry> sources = bo_entries_;
    amdf_gpu_kfd_device_lock_memory(device_, AMDF_GPU_KFD_MEMORY_PRIORITY_MAP);
    for (const auto& update : updates) {
      drm_amdgpu_gem_va va = {
          .handle = bo_entries_[update.backing].bo_handle,
          .operation = AMDGPU_VA_OP_REPLACE,
          .flags = AMDGPU_VM_DELAY_UPDATE | AMDGPU_VM_PAGE_READABLE |
                   AMDGPU_VM_PAGE_WRITEABLE,
      };
      va.va_address = update.address;
      va.map_size = update.byte_length;
      va.offset_in_bo = update.source_offset;
      Ioctl(DRM_IOCTL_AMDGPU_GEM_VA, &va, "replace batched sparse mapping");
    }
    PublishMappings(sources);
    amdf_gpu_kfd_device_unlock_memory(device_);
  }

  void ClearMappings(std::span<const MappingUpdate> updates) {
    std::vector<drm_amdgpu_bo_list_entry> sources = bo_entries_;
    amdf_gpu_kfd_device_lock_memory(device_, AMDF_GPU_KFD_MEMORY_PRIORITY_MAP);
    for (const auto& update : updates) {
      drm_amdgpu_gem_va va = {
          .handle = 0,
          .operation = AMDGPU_VA_OP_CLEAR,
          .flags = AMDGPU_VM_DELAY_UPDATE,
      };
      va.va_address = update.address;
      va.map_size = update.byte_length;
      Ioctl(DRM_IOCTL_AMDGPU_GEM_VA, &va, "clear batched sparse mapping");
    }
    PublishMappings(sources);
    amdf_gpu_kfd_device_unlock_memory(device_);
  }

  // Maps one backing range using separate delayed replacements no larger than
  // the requested chunk so no update can materialize a leaf PDE fragment.
  void ReplaceRangeChunked(uint64_t address, uint64_t byte_length,
                           uint32_t backing, uint64_t chunk_bytes) {
    std::vector<drm_amdgpu_bo_list_entry> sources = {bo_entries_[backing],
                                                     bo_entries_.back()};
    amdf_gpu_kfd_device_lock_memory(device_, AMDF_GPU_KFD_MEMORY_PRIORITY_MAP);
    for (uint64_t offset = 0; offset < byte_length; offset += chunk_bytes) {
      const uint64_t length = std::min(chunk_bytes, byte_length - offset);
      drm_amdgpu_gem_va update = {
          .handle = bo_entries_[backing].bo_handle,
          .operation = AMDGPU_VA_OP_REPLACE,
          .flags = AMDGPU_VM_DELAY_UPDATE | AMDGPU_VM_PAGE_READABLE |
                   AMDGPU_VM_PAGE_WRITEABLE,
      };
      update.va_address = address + offset;
      update.map_size = length;
      update.offset_in_bo = offset;
      Ioctl(DRM_IOCTL_AMDGPU_GEM_VA, &update, "replace sparse mapping chunk");
    }
    PublishMappings(sources);
    amdf_gpu_kfd_device_unlock_memory(device_);
  }

 private:
  amdf_gpu_kfd_buffer_result_t Allocate(
      uint64_t byte_length, uint32_t flags,
      amdf_gpu_kfd_buffer_host_access_t host_access,
      amdf_gpu_kfd_buffer_t** out_buffer) {
    amdf_gpu_kfd_buffer_create_info_t create = {
        .native_flags = flags | AMDF_GPU_KFD_ALLOC_MEM_FLAGS_WRITABLE,
        .byte_length = byte_length,
        .alignment = device_->page_size,
        .host_access = host_access,
    };
    amdf_gpu_kfd_buffer_result_t result = {};
    RequireStatus(
        amdf_gpu_kfd_buffer_create(device_, &create, out_buffer, &result),
        "allocate retained native backing");
    return result;
  }

  uint32_t Import(amdf_gpu_kfd_buffer_t* buffer) {
    kfd_ioctl_export_dmabuf_args export_args = {};
    export_args.handle = amdf_gpu_kfd_buffer_handle(buffer);
    export_args.flags = O_CLOEXEC;
    Require(
        ioctl(device_->descriptor, AMDKFD_IOC_EXPORT_DMABUF, &export_args) == 0,
        "export KFD backing");
    drm_prime_handle import_args = {
        .fd = static_cast<int>(export_args.dmabuf_fd),
    };
    Ioctl(DRM_IOCTL_PRIME_FD_TO_HANDLE, &import_args,
          "import backing into exact VM");
    Require(close(import_args.fd) == 0, "close temporary DMA-BUF transport");
    return import_args.handle;
  }

  void Ioctl(unsigned long request, void* arguments, const char* operation) {
    Require(ioctl(device_->render_descriptor, request, arguments) == 0,
            operation);
  }

  void Update(uint32_t operation, uint32_t handle, uint64_t address,
              uint64_t byte_length) {
    drm_amdgpu_gem_va update = {
        .handle = handle,
        .operation = operation,
        .flags = AMDGPU_VM_DELAY_UPDATE | AMDGPU_VM_PAGE_READABLE |
                 AMDGPU_VM_PAGE_WRITEABLE,
    };
    update.va_address = address;
    update.map_size = byte_length;
    Ioctl(DRM_IOCTL_AMDGPU_GEM_VA, &update, "change sparse mapping");
  }

  void PublishMappings(std::span<const drm_amdgpu_bo_list_entry> sources) {
    // Realize the new sources' delayed PTEs and the VM's freed mappings/PDEs,
    // then inspect execution status before KFD invalidation below. This list
    // contains the current update's sources and the fixed publication IB,
    // never a walk of old mappings or resources referenced by UMQ commands.
    drm_amdgpu_cs_chunk_ib ib = {};
    ib.va_start = nop_address_;
    ib.ib_bytes = ip_.ib_size_alignment;
    ib.ip_type = AMDGPU_HW_IP_DMA;
    ib.ring = ring_;
    drm_amdgpu_bo_list_in list = {
        .operation = AMDGPU_BO_LIST_OP_CREATE,
        .bo_number = static_cast<uint32_t>(sources.size()),
        .bo_info_size = sizeof(sources[0]),
    };
    list.bo_info_ptr = reinterpret_cast<uintptr_t>(sources.data());
    std::array<drm_amdgpu_cs_chunk, 2> chunks = {};
    chunks[0].chunk_id = AMDGPU_CHUNK_ID_IB;
    chunks[0].length_dw = sizeof(ib) / 4;
    chunks[0].chunk_data = reinterpret_cast<uintptr_t>(&ib);
    chunks[1].chunk_id = AMDGPU_CHUNK_ID_BO_HANDLES;
    chunks[1].length_dw = sizeof(list) / 4;
    chunks[1].chunk_data = reinterpret_cast<uintptr_t>(&list);
    const uint64_t pointers[] = {reinterpret_cast<uintptr_t>(&chunks[0]),
                                 reinterpret_cast<uintptr_t>(&chunks[1])};
    drm_amdgpu_cs submit = {};
    submit.in.ctx_id = context_;
    submit.in.num_chunks = 2;
    submit.in.chunks = reinterpret_cast<uintptr_t>(pointers);
    _mm_mfence();
    Ioctl(DRM_IOCTL_AMDGPU_CS, &submit, "submit mapping-publication NOP");
    drm_amdgpu_fence_to_handle export_fence = {};
    export_fence.in.fence.ctx_id = context_;
    export_fence.in.fence.ip_type = AMDGPU_HW_IP_DMA;
    export_fence.in.fence.ring = ring_;
    export_fence.in.fence.seq_no = submit.out.handle;
    export_fence.in.what = AMDGPU_FENCE_TO_HANDLE_GET_SYNC_FILE_FD;
    Ioctl(DRM_IOCTL_AMDGPU_FENCE_TO_HANDLE, &export_fence,
          "export publication fence");
    const int descriptor = static_cast<int>(export_fence.out.handle);
    drm_amdgpu_wait_cs wait = {};
    wait.in.handle = submit.out.handle;
    wait.in.timeout = UINT64_MAX;
    wait.in.ip_type = AMDGPU_HW_IP_DMA;
    wait.in.ctx_id = context_;
    wait.in.ring = ring_;
    Ioctl(DRM_IOCTL_AMDGPU_WAIT_CS, &wait, "wait for mapping publication");
    Require(wait.out.status == 0, "mapping-publication fence signaled");
    sync_file_info info = {};
    Require(ioctl(descriptor, SYNC_IOC_FILE_INFO, &info) == 0,
            "query mapping-publication execution status");
    Require(info.status == 1, "mapping-publication execution succeeded");
    Require(close(descriptor) == 0, "close publication fence");

    // CPU page-table updates can advance tlb_seq without creating a compute
    // PASID flush fence. A DRM scheduling fence alone does not invalidate an
    // already-running KFD queue's translations. Reaffirming this existing KFD
    // mapping runs the native synchronization/PASID-flush path: already-mapped
    // attachments are skipped, without adding another attachment or backing.
    // KFD does not propagate the flush result; this healthy-path regression
    // cannot establish error-bearing invalidation or detach semantics.
    const uint32_t gpu_id = device_->topology.gpu_id;
    kfd_ioctl_map_memory_to_gpu_args ready = {};
    ready.handle = amdf_gpu_kfd_buffer_handle(transport_);
    ready.device_ids_array_ptr = reinterpret_cast<uintptr_t>(&gpu_id);
    ready.n_devices = 1;
    Require(
        ioctl(device_->descriptor, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &ready) == 0,
        "complete KFD mapping readiness");
    Require(ready.n_success == 1, "KFD mapping readiness completed for device");
  }

  bool compute_ = false;
  amdf_gpu_kfd_buffer_t* code_ = nullptr;
  uint64_t code_address_ = 0;
  uint64_t kernel_object_ = 0;
  amdf_gpu_kfd_buffer_t* signal_ = nullptr;
  uint64_t signal_address_ = 0;
  volatile uint64_t* signal_host_ = nullptr;
  uint64_t compute_packets_ = 0;

  // Backing extent allocated for each retained native slab. Existing tests
  // keep the default 2 MiB slab; focused geometry tests may enlarge it.
  uint64_t backing_byte_length = kSparseSlabByteLength;
  bool force_backing_gtt = false;

  // Native lifetime policy exercised by this process-local test instance.
  amdf_native_lifetime_t lifetime_;
  // Cold platform discovery/connection owner.
  amdf_platform_instance_t* platform_ = nullptr;
  // Open immutable native endpoint, outliving the device.
  amdf_platform_endpoint_t* endpoint_ = nullptr;
  // Discovered native SDMA user queue contract for the selected endpoint.
  amdf_queue_family_info_t queue_family_ = {};
  // Shared KFD connection and per-device VM owner.
  amdf_gpu_umd_instance_t* instance_ = nullptr;
  // Native execution domain borrowed by buffers and queues.
  amdf_gpu_umd_device_t* device_ = nullptr;
  // Fixed native queue retained across every mapping transition.
  amdf_gpu_umd_user_queue_t* queue_ = nullptr;
  // Borrowed CPU view of queue-owned producer storage.
  amdf_gpu_umd_user_queue_mapping_t* queue_mapping_ = nullptr;
  // Direct producer addresses and word widths.
  amdf_gpu_umd_user_queue_mapping_result_t queue_view_ = {};
  // Actual queue ring capacity in bytes.
  uint64_t ring_byte_length_ = 0;
  // Next monotonic SDMA ring publication position in bytes.
  uint64_t frontier_ = 0;
  // Exact byte length reserved at each sparse root.
  uint64_t reservation_byte_length_ = 0;
  // Retained physical slabs with unchanged original aliases.
  std::vector<amdf_gpu_kfd_buffer_t*> backing_;
  // Coherent upload/readback/capture/completion/NOP storage.
  amdf_gpu_kfd_buffer_t* transport_ = nullptr;
  // Coherent CPU completion word written after all SDMA transfers.
  uint32_t* completion_ = nullptr;
  // Stable all-zero IB used only for mapping publication.
  uint64_t nop_address_ = 0;
  // Imported handles used for cold mapping publication, never UMQ submission.
  std::vector<drm_amdgpu_bo_list_entry> bo_entries_;
  // Native DRM scheduling context for mapping-publication IBs.
  uint32_t context_ = 0;
  // Queried native DMA ring ordinal.
  uint32_t ring_ = 0;
  // Queried alignment requirements for native DMA IBs.
  drm_amdgpu_info_hw_ip ip_ = {};
};

class KfdSparseMappingTest
    : public ::testing::TestWithParam<amdf_native_lifetime_t> {};

TEST_P(KfdSparseMappingTest, ReplacesRetainedBackingBeforeImmediateAccess) {
  KfdSparseMappingBackend backend(GetParam());
  if (!backend.Prepare()) {
    GTEST_SKIP() << "No KFD native SDMA user queue supports lifetime "
                 << GetParam()
                 << "; mapping replacement has not been exercised";
  }
  ExerciseSparseMappingReplacement(backend);
}

// New partial-clear scenarios use instance-scoped native lifetime: a
// process-scoped VM acquisition is retained for the lifetime of the gtest
// process, so only the existing replacement test takes a PROCESS parameter.
class KfdSparseMappingInstanceTest : public ::testing::Test {};

TEST_F(KfdSparseMappingInstanceTest, PreservesPrefixAcrossPartialClear) {
  KfdSparseMappingBackend backend(AMDF_NATIVE_LIFETIME_INSTANCE);
  if (!backend.Prepare()) {
    GTEST_SKIP() << "No KFD native SDMA user queue supports lifetime "
                 << AMDF_NATIVE_LIFETIME_INSTANCE
                 << "; partial clear has not been exercised";
  }
  constexpr uint64_t kPayloadBytes = kSparseSlabByteLength;
  backend.Initialize(1, 8 * kSparseSlabByteLength, kPayloadBytes);
  const uint64_t reservation_base = backend.reservation_addresses[0];
  const uint64_t aligned_base = (reservation_base + kSparseSlabByteLength - 1) &
                                ~(kSparseSlabByteLength - 1);
  const uint64_t aligned_offset = aligned_base - reservation_base;
  SparseMapping mapping = {0, aligned_offset, 0};
  backend.Attach(std::span(&mapping, 1));
  const size_t word_count = kPayloadBytes / sizeof(uint32_t);
  for (size_t i = 0; i < word_count; ++i) {
    backend.upload[i] = SparsePattern(1, static_cast<uint32_t>(i));
    backend.readback[i] = 0;
  }
  SparseRange full_range = {0, aligned_offset, kPayloadBytes};
  ExecuteSparseTransfer(
      backend, SparseTransferCommands(backend, std::span(&full_range, 1),
                                      std::span(&mapping, 1),
                                      SparseTransfer::kUpload, 1));
  ExecuteSparseTransfer(
      backend, SparseTransferCommands(backend, std::span(&full_range, 1),
                                      std::span(&mapping, 1),
                                      SparseTransfer::kReadback, 2));
  ASSERT_TRUE(CheckSparseWords("initial partial-clear mapping",
                               backend.readback, word_count, 1));

  // Clear only the upper half of the slab. The logical mapping prefix remains
  // installed, but the clear starts inside the mapped 2 MiB PTE fragment.
  constexpr uint64_t kRetainedPrefix = kSparseSlabByteLength / 2;
  backend.ClearRange(aligned_base + kRetainedPrefix,
                     kSparseSlabByteLength - kRetainedPrefix);

  // A page just before the clear boundary was never in the cleared range.
  constexpr uint64_t kProbeOffset = kRetainedPrefix - 4096;
  SparseRange probe_range = {0, aligned_offset + kProbeOffset, 4096};
  ExecuteSparseTransfer(
      backend, SparseTransferCommands(backend, std::span(&probe_range, 1),
                                      std::span(&mapping, 1),
                                      SparseTransfer::kReadback, 3));
  EXPECT_EQ(backend.readback[0], SparsePattern(1, kProbeOffset / 4));
  std::fprintf(stderr, "partial-clear prefix probe completed\n");
  backend.Detach(std::span(&mapping, 1));
  backend.Release();
}

TEST_F(KfdSparseMappingInstanceTest,
       PreservesPrefixAcrossPartialClearChunkedMap) {
  KfdSparseMappingBackend backend(AMDF_NATIVE_LIFETIME_INSTANCE);
  if (!backend.Prepare()) {
    GTEST_SKIP() << "No KFD native SDMA user queue supports lifetime "
                 << AMDF_NATIVE_LIFETIME_INSTANCE
                 << "; chunked partial clear has not been exercised";
  }
  constexpr uint64_t kPayloadBytes = kSparseSlabByteLength;
  backend.Initialize(1, 8 * kSparseSlabByteLength, kPayloadBytes);
  const uint64_t reservation_base = backend.reservation_addresses[0];
  const uint64_t aligned_base = (reservation_base + kSparseSlabByteLength - 1) &
                                ~(kSparseSlabByteLength - 1);
  const uint64_t aligned_offset = aligned_base - reservation_base;
  constexpr uint64_t kChunkBytes = 1024 * 1024;
  backend.ReplaceRangeChunked(aligned_base, kPayloadBytes, 0, kChunkBytes);
  SparseMapping mapping = {0, aligned_offset, 0};
  const size_t word_count = kPayloadBytes / sizeof(uint32_t);
  for (size_t i = 0; i < word_count; ++i) {
    backend.upload[i] = SparsePattern(2, static_cast<uint32_t>(i));
    backend.readback[i] = 0;
  }
  SparseRange full_range = {0, aligned_offset, kPayloadBytes};
  ExecuteSparseTransfer(
      backend, SparseTransferCommands(backend, std::span(&full_range, 1),
                                      std::span(&mapping, 1),
                                      SparseTransfer::kUpload, 1));
  ExecuteSparseTransfer(
      backend, SparseTransferCommands(backend, std::span(&full_range, 1),
                                      std::span(&mapping, 1),
                                      SparseTransfer::kReadback, 2));
  ASSERT_TRUE(CheckSparseWords("initial chunked partial-clear mapping",
                               backend.readback, word_count, 2));

  // Clear only a suffix starting unaligned inside the second 1 MiB chunk.
  constexpr uint64_t kRetainedPrefix = kSparseSlabByteLength - 512 * 1024;
  backend.ClearRange(aligned_base + kRetainedPrefix,
                     kSparseSlabByteLength - kRetainedPrefix);
  constexpr uint64_t kProbeOffset = kRetainedPrefix - 4096;
  SparseRange probe_range = {0, aligned_offset + kProbeOffset, 4096};
  ExecuteSparseTransfer(
      backend, SparseTransferCommands(backend, std::span(&probe_range, 1),
                                      std::span(&mapping, 1),
                                      SparseTransfer::kReadback, 3));
  EXPECT_EQ(backend.readback[0], SparsePattern(2, kProbeOffset / 4));
  std::fprintf(stderr, "chunked partial-clear prefix probe completed\n");
  backend.Detach(std::span(&mapping, 1));
  backend.Release();
}

TEST_F(KfdSparseMappingInstanceTest,
       PreservesPrefixAcrossUnalignedPartialClear) {
  KfdSparseMappingBackend backend(AMDF_NATIVE_LIFETIME_INSTANCE);
  if (!backend.Prepare()) {
    GTEST_SKIP() << "No KFD native SDMA user queue supports lifetime "
                 << AMDF_NATIVE_LIFETIME_INSTANCE
                 << "; unaligned partial clear has not been exercised";
  }
  constexpr uint64_t kPayloadBytes = kSparseSlabByteLength;
  backend.Initialize(1, 8 * kSparseSlabByteLength, kPayloadBytes);
  const uint64_t reservation_base = backend.reservation_addresses[0];
  constexpr uint64_t kLowBits = 0x198000;
  constexpr uint64_t kMask = kSparseSlabByteLength - 1;
  const uint64_t aligned_offset =
      (kLowBits - (reservation_base & kMask) + kSparseSlabByteLength) & kMask;
  const uint64_t map_base = reservation_base + aligned_offset;
  SparseMapping mapping = {0, aligned_offset, 0};
  backend.Attach(std::span(&mapping, 1));
  const size_t word_count = kPayloadBytes / sizeof(uint32_t);
  for (size_t i = 0; i < word_count; ++i) {
    backend.upload[i] = SparsePattern(3, static_cast<uint32_t>(i));
    backend.readback[i] = 0;
  }
  SparseRange full_range = {0, aligned_offset, kPayloadBytes};
  ExecuteSparseTransfer(
      backend, SparseTransferCommands(backend, std::span(&full_range, 1),
                                      std::span(&mapping, 1),
                                      SparseTransfer::kUpload, 1));

  // Reproduce the model's unaligned slot geometry: prefix 0xFE000, clear
  // suffix, and probe 0xE000 before the clear boundary.
  constexpr uint64_t kRetainedPrefix = 0xFE000;
  backend.ClearRange(map_base + kRetainedPrefix,
                     kPayloadBytes - kRetainedPrefix);
  constexpr uint64_t kProbeOffset = kRetainedPrefix - 0xE000;
  SparseRange probe_range = {0, aligned_offset + kProbeOffset, 4096};
  ExecuteSparseTransfer(
      backend, SparseTransferCommands(backend, std::span(&probe_range, 1),
                                      std::span(&mapping, 1),
                                      SparseTransfer::kReadback, 4));
  EXPECT_EQ(backend.readback[0], SparsePattern(3, kProbeOffset / 4));
  // Also write the retained prefix after the partial clear, matching model
  // kernels that write into the still-mapped prefix.
  for (uint32_t i = 0; i < 4096 / sizeof(uint32_t); ++i) {
    backend.upload[i] = SparsePattern(5, i);
  }
  ExecuteSparseTransfer(
      backend, SparseTransferCommands(backend, std::span(&probe_range, 1),
                                      std::span(&mapping, 1),
                                      SparseTransfer::kUpload, 5));
  ExecuteSparseTransfer(
      backend, SparseTransferCommands(backend, std::span(&probe_range, 1),
                                      std::span(&mapping, 1),
                                      SparseTransfer::kReadback, 6));
  EXPECT_EQ(backend.readback[0], SparsePattern(5, 0));
  std::fprintf(stderr, "unaligned partial-clear prefix probe completed\n");
  backend.Detach(std::span(&mapping, 1));
  backend.Release();
}

TEST_F(KfdSparseMappingInstanceTest, ColdPrefixAfterPartialClear) {
  KfdSparseMappingBackend backend(AMDF_NATIVE_LIFETIME_INSTANCE);
  if (!backend.Prepare()) {
    GTEST_SKIP() << "No KFD native SDMA user queue supports lifetime "
                 << AMDF_NATIVE_LIFETIME_INSTANCE
                 << "; cold prefix clear has not been exercised";
  }
  constexpr uint64_t kPayloadBytes = 0xF7A000;
  backend.SetBackingByteLength(64ULL * 1024 * 1024);
  backend.Initialize(1, 32ULL * 1024 * 1024, kPayloadBytes);
  const uint64_t reservation_base = backend.reservation_addresses[0];
  constexpr uint64_t kLowBits = 0x198000;
  constexpr uint64_t kMask = kSparseSlabByteLength - 1;
  const uint64_t aligned_offset =
      (kLowBits - (reservation_base & kMask) + kSparseSlabByteLength) & kMask;
  const uint64_t map_base = reservation_base + aligned_offset;
  // Map the BO without touching any page, then clear the suffix. The retained
  // prefix has never populated a TLB entry, so its first access after the
  // clear must resolve from the PTEs the publish path installed.
  SparseMapping mapping = {0, aligned_offset, 0};
  backend.ReplaceRangeChunked(map_base, kPayloadBytes, 0, kPayloadBytes);
  backend.Attach(std::span(&mapping, 1));
  constexpr uint64_t kRetainedPrefix = 0xFE000;
  backend.ClearRange(map_base + kRetainedPrefix,
                     kPayloadBytes - kRetainedPrefix);
  constexpr uint64_t kProbeOffset = kRetainedPrefix - 0xE000;
  for (uint32_t i = 0; i < 4096 / sizeof(uint32_t); ++i) {
    backend.upload[i] = SparsePattern(8, i);
    backend.readback[i] = 0;
  }
  SparseRange probe_range = {0, aligned_offset + kProbeOffset, 4096};
  ExecuteSparseTransfer(
      backend, SparseTransferCommands(backend, std::span(&probe_range, 1),
                                      std::span(&mapping, 1),
                                      SparseTransfer::kUpload, 1));
  ExecuteSparseTransfer(
      backend, SparseTransferCommands(backend, std::span(&probe_range, 1),
                                      std::span(&mapping, 1),
                                      SparseTransfer::kReadback, 2));
  EXPECT_EQ(backend.readback[0], SparsePattern(8, 0));
  backend.Detach(std::span(&mapping, 1));
  backend.Release();
}

TEST_F(KfdSparseMappingInstanceTest, ColdPrefixBatchedVramPartialClears) {
  KfdSparseMappingBackend backend(AMDF_NATIVE_LIFETIME_INSTANCE);
  if (!backend.Prepare()) {
    GTEST_SKIP() << "No KFD native SDMA user queue supports lifetime "
                 << AMDF_NATIVE_LIFETIME_INSTANCE
                 << "; cold batched prefix clear has not been exercised";
  }
  backend.SetBackingByteLength(64ULL * 1024 * 1024);
  backend.Initialize(1, 1024ULL * 1024 * 1024, 4096);
  const uint64_t reservation_base = backend.reservation_addresses[0];
  constexpr uint64_t kLowBits = 0x198000;
  constexpr uint64_t kMask = kSparseSlabByteLength - 1;
  const uint64_t aligned_offset =
      (kLowBits - (reservation_base & kMask) + kSparseSlabByteLength) & kMask;
  const uint64_t slot_base = reservation_base + aligned_offset;
  // Relative offsets of the five same-BO slices in the model's 24.78 GB state
  // reservation (derived from the real VA geometry; each has a different
  // 2 MiB fragment alignment).
  constexpr uint64_t kSlotDeltas[] = {0, 0xE12C000, 0x1C258000, 0x2A384000,
                                      0x384B0000};
  constexpr uint64_t kSlotLengths[] = {0xF7A000, 0xF7A000, 0xF7A000, 0xF7A000,
                                       0x218000};
  constexpr uint64_t kRetainedPrefix = 0xFE000;
  KfdSparseMappingBackend::MappingUpdate maps[5];
  KfdSparseMappingBackend::MappingUpdate clears[5];
  uint64_t source_offset = 0;
  for (uint32_t i = 0; i < 5; ++i) {
    const uint64_t address = slot_base + kSlotDeltas[i];
    maps[i] = {0, address, source_offset, kSlotLengths[i]};
    clears[i] = {0, address + kRetainedPrefix, 0,
                 kSlotLengths[i] - kRetainedPrefix};
    source_offset += kSlotLengths[i];
  }
  backend.ReplaceMappings(std::span(maps, 5));
  for (uint32_t i = 0; i < 4096 / sizeof(uint32_t); ++i) {
    backend.upload[i] = SparsePattern(9, i);
    backend.readback[i] = 0;
  }
  SparseMapping mapping = {0, aligned_offset, 0};
  constexpr uint64_t kProbeOffset = kRetainedPrefix - 0xE000;
  SparseRange probe_range = {0, aligned_offset + kProbeOffset, 4096};
  // No access before the clear: the first translation of the retained prefix
  // happens after the partial clears have been published.
  backend.ClearMappings(std::span(clears, 5));
  ExecuteSparseTransfer(
      backend, SparseTransferCommands(backend, std::span(&probe_range, 1),
                                      std::span(&mapping, 1),
                                      SparseTransfer::kUpload, 1));
  ExecuteSparseTransfer(
      backend, SparseTransferCommands(backend, std::span(&probe_range, 1),
                                      std::span(&mapping, 1),
                                      SparseTransfer::kReadback, 2));
  EXPECT_EQ(backend.readback[0], SparsePattern(9, 0));
  backend.Release();
}

TEST_F(KfdSparseMappingInstanceTest,
       PreservesPrefixAcrossSplitAlignedMappingPartialClear) {
  KfdSparseMappingBackend backend(AMDF_NATIVE_LIFETIME_INSTANCE);
  if (!backend.Prepare()) {
    GTEST_SKIP() << "No KFD native SDMA user queue supports lifetime "
                 << AMDF_NATIVE_LIFETIME_INSTANCE
                 << "; split-aligned partial clear has not been exercised";
  }
  constexpr uint64_t kPayloadBytes = 0xF7A000;
  backend.SetBackingByteLength(64ULL * 1024 * 1024);
  backend.Initialize(1, 32ULL * 1024 * 1024, kPayloadBytes);
  const uint64_t reservation_base = backend.reservation_addresses[0];
  constexpr uint64_t kLowBits = 0x198000;
  constexpr uint64_t kMask = kSparseSlabByteLength - 1;
  const uint64_t aligned_offset =
      (kLowBits - (reservation_base & kMask) + kSparseSlabByteLength) & kMask;
  const uint64_t map_base = reservation_base + aligned_offset;
  // Replicate the runtime's fragment-aware replacement split: an unaligned
  // leading run, then a 2 MiB-aligned remainder long enough to materialize a
  // leaf PDE/PTE fragment across the block that the later partial clear
  // splits.
  const uint64_t prefix = kSparseSlabByteLength - (map_base & kMask);
  constexpr uint64_t kBoundary = 1;
  (void)kBoundary;
  KfdSparseMappingBackend::MappingUpdate maps[2] = {
      {0, map_base, 0, prefix},
      {0, map_base + prefix, prefix, kPayloadBytes - prefix},
  };
  backend.ReplaceMappings(std::span(maps, 2));
  constexpr uint64_t kRetainedPrefix = 0xFE000;
  backend.ClearRange(map_base + kRetainedPrefix,
                     kPayloadBytes - kRetainedPrefix);
  constexpr uint64_t kProbeOffset = kRetainedPrefix - 0xE000;
  for (uint32_t i = 0; i < 4096 / sizeof(uint32_t); ++i) {
    backend.upload[i] = SparsePattern(10, i);
    backend.readback[i] = 0;
  }
  SparseMapping mapping = {0, aligned_offset, 0};
  SparseRange probe_range = {0, aligned_offset + kProbeOffset, 4096};
  ExecuteSparseTransfer(
      backend, SparseTransferCommands(backend, std::span(&probe_range, 1),
                                      std::span(&mapping, 1),
                                      SparseTransfer::kUpload, 1));
  ExecuteSparseTransfer(
      backend, SparseTransferCommands(backend, std::span(&probe_range, 1),
                                      std::span(&mapping, 1),
                                      SparseTransfer::kReadback, 2));
  EXPECT_EQ(backend.readback[0], SparsePattern(10, 0));
  backend.Detach(std::span(&mapping, 1));
  backend.Release();
}

TEST_F(KfdSparseMappingInstanceTest,
       ColdPrefixAcrossRuntimeSplitBatchedClears) {
  KfdSparseMappingBackend backend(AMDF_NATIVE_LIFETIME_INSTANCE);
  if (!backend.Prepare()) {
    GTEST_SKIP() << "No KFD native SDMA user queue supports lifetime "
                 << AMDF_NATIVE_LIFETIME_INSTANCE
                 << "; runtime-split batched clear has not been exercised";
  }
  backend.SetBackingByteLength(64ULL * 1024 * 1024);
  backend.Initialize(1, 4ULL * 1024 * 1024 * 1024, 4096);
  const uint64_t reservation_base = backend.reservation_addresses[0];
  constexpr uint64_t kMask = kSparseSlabByteLength - 1;
  // Match the real row arena reservation's 1 GiB phase (0x3b400000), so the
  // five slices land at the model's addresses modulo 1 GiB as well as 2 MiB.
  constexpr uint64_t kTargetPhase1G = 0x3bd98000;
  const uint64_t aligned_offset =
      (kTargetPhase1G - (reservation_base & 0x3fffffffULL)) & 0x3fffffffULL;
  const uint64_t slot_base = reservation_base + aligned_offset;
  constexpr uint64_t kSlotDeltas[] = {0, 0xE12C000, 0x1C258000, 0x2A384000,
                                      0x384B0000};
  constexpr uint64_t kSlotLengths[] = {0xF7A000, 0xF7A000, 0xF7A000, 0xF7A000,
                                       0x218000};
  constexpr uint64_t kRetainedPrefix = 0xFE000;
  std::vector<KfdSparseMappingBackend::MappingUpdate> maps;
  std::vector<KfdSparseMappingBackend::MappingUpdate> clears;
  uint64_t source_offset = 0;
  for (uint32_t i = 0; i < 5; ++i) {
    const uint64_t address = slot_base + kSlotDeltas[i];
    const uint64_t length = kSlotLengths[i];
    uint64_t prefix = kSparseSlabByteLength - (address & kMask);
    if ((address & (2 * kMask)) != 0 &&
        length >= prefix + kSparseSlabByteLength) {
      maps.push_back({0, address, source_offset, prefix});
      maps.push_back(
          {0, address + prefix, source_offset + prefix, length - prefix});
    } else {
      maps.push_back({0, address, source_offset, length});
    }
    clears.push_back(
        {0, address + kRetainedPrefix, 0, length - kRetainedPrefix});
    source_offset += length;
  }
  backend.ReplaceMappings(std::span(maps.data(), maps.size()));
  backend.ClearMappings(std::span(clears.data(), clears.size()));
  SparseMapping mapping = {0, aligned_offset, 0};
  constexpr uint64_t kProbeOffset = kRetainedPrefix - 0xE000;
  for (uint32_t i = 0; i < 5; ++i) {
    for (uint32_t j = 0; j < 4096 / sizeof(uint32_t); ++j) {
      backend.upload[j] = SparsePattern(11 + i, j);
      backend.readback[j] = 0;
    }
    SparseRange probe_range = {
        0, aligned_offset + kSlotDeltas[i] + kProbeOffset, 4096};
    ExecuteSparseTransfer(
        backend, SparseTransferCommands(backend, std::span(&probe_range, 1),
                                        std::span(&mapping, 1),
                                        SparseTransfer::kUpload, 1));
    ExecuteSparseTransfer(
        backend, SparseTransferCommands(backend, std::span(&probe_range, 1),
                                        std::span(&mapping, 1),
                                        SparseTransfer::kReadback, 2));
    EXPECT_EQ(backend.readback[0], SparsePattern(11 + i, 0));
  }
  backend.Detach(std::span(&mapping, 1));
  backend.Release();
}

TEST_F(KfdSparseMappingInstanceTest,
       PreservesPrefixAcrossLargeMappingPartialClear) {
  KfdSparseMappingBackend backend(AMDF_NATIVE_LIFETIME_INSTANCE);
  if (!backend.Prepare()) {
    GTEST_SKIP() << "No KFD native SDMA user queue supports lifetime "
                 << AMDF_NATIVE_LIFETIME_INSTANCE
                 << "; large-mapping partial clear has not been exercised";
  }
  constexpr uint64_t kPayloadBytes = 0xF7A000;
  backend.SetBackingByteLength(64ULL * 1024 * 1024);
  backend.Initialize(1, 32ULL * 1024 * 1024, kPayloadBytes);
  const uint64_t reservation_base = backend.reservation_addresses[0];
  constexpr uint64_t kLowBits = 0x198000;
  constexpr uint64_t kMask = kSparseSlabByteLength - 1;
  const uint64_t aligned_offset =
      (kLowBits - (reservation_base & kMask) + kSparseSlabByteLength) & kMask;
  const uint64_t map_base = reservation_base + aligned_offset;
  backend.ReplaceRangeChunked(map_base, kPayloadBytes, 0, kPayloadBytes);
  const size_t word_count = kPayloadBytes / sizeof(uint32_t);
  for (size_t i = 0; i < word_count; ++i) {
    backend.upload[i] = SparsePattern(4, static_cast<uint32_t>(i));
    backend.readback[i] = 0;
  }
  SparseMapping mapping = {0, aligned_offset, 0};
  SparseRange full_range = {0, aligned_offset, kPayloadBytes};
  ExecuteSparseTransfer(
      backend, SparseTransferCommands(backend, std::span(&full_range, 1),
                                      std::span(&mapping, 1),
                                      SparseTransfer::kUpload, 1));
  ExecuteSparseTransfer(
      backend, SparseTransferCommands(backend, std::span(&full_range, 1),
                                      std::span(&mapping, 1),
                                      SparseTransfer::kReadback, 2));
  ASSERT_TRUE(CheckSparseWords("initial large partial-clear mapping",
                               backend.readback, word_count, 4));

  constexpr uint64_t kRetainedPrefix = 0xFE000;
  backend.ClearRange(map_base + kRetainedPrefix,
                     kPayloadBytes - kRetainedPrefix);
  constexpr uint64_t kProbeOffset = kRetainedPrefix - 0xE000;
  SparseRange probe_range = {0, aligned_offset + kProbeOffset, 4096};
  ExecuteSparseTransfer(
      backend, SparseTransferCommands(backend, std::span(&probe_range, 1),
                                      std::span(&mapping, 1),
                                      SparseTransfer::kReadback, 3));
  EXPECT_EQ(backend.readback[0], SparsePattern(4, kProbeOffset / 4));
  std::fprintf(stderr, "large-mapping partial-clear prefix probe completed\n");
  backend.Release();
}

TEST_F(KfdSparseMappingInstanceTest,
       PreservesPrefixAcrossBatchedSameBoPartialClears) {
  KfdSparseMappingBackend backend(AMDF_NATIVE_LIFETIME_INSTANCE);
  if (!backend.Prepare()) {
    GTEST_SKIP() << "No KFD native SDMA user queue supports lifetime "
                 << AMDF_NATIVE_LIFETIME_INSTANCE
                 << "; batched partial clears have not been exercised";
  }
  backend.SetBackingByteLength(64ULL * 1024 * 1024);
  backend.ForceBackingGtt(true);
  backend.Initialize(1, 128ULL * 1024 * 1024, 4096);
  const uint64_t reservation_base = backend.reservation_addresses[0];
  constexpr uint64_t kLowBits = 0x198000;
  constexpr uint64_t kMask = kSparseSlabByteLength - 1;
  const uint64_t aligned_offset =
      (kLowBits - (reservation_base & kMask) + kSparseSlabByteLength) & kMask;
  const uint64_t slot_base = reservation_base + aligned_offset;
  constexpr uint64_t kSlotStride = 16ULL * 1024 * 1024;
  constexpr uint64_t kSlotLengths[] = {0xF7A000, 0xF7A000, 0xF7A000, 0xF7A000,
                                       0x218000};
  constexpr uint64_t kRetainedPrefix = 0xFE000;
  KfdSparseMappingBackend::MappingUpdate maps[5];
  KfdSparseMappingBackend::MappingUpdate clears[5];
  uint64_t source_offset = 0;
  for (uint32_t i = 0; i < 5; ++i) {
    const uint64_t address = slot_base + i * kSlotStride;
    maps[i] = {0, address, source_offset, kSlotLengths[i]};
    clears[i] = {0, address + kRetainedPrefix, 0,
                 kSlotLengths[i] - kRetainedPrefix};
    source_offset += kSlotLengths[i];
  }
  backend.ReplaceMappings(std::span(maps, 5));
  for (uint32_t i = 0; i < 4096 / sizeof(uint32_t); ++i) {
    backend.upload[i] = SparsePattern(6, i);
    backend.readback[i] = 0;
  }
  SparseMapping mapping = {0, aligned_offset, 0};
  constexpr uint64_t kProbeOffset = kRetainedPrefix - 0xE000;
  SparseRange probe_range = {0, aligned_offset + kProbeOffset, 4096};
  ExecuteSparseTransfer(
      backend, SparseTransferCommands(backend, std::span(&probe_range, 1),
                                      std::span(&mapping, 1),
                                      SparseTransfer::kUpload, 1));
  ExecuteSparseTransfer(
      backend, SparseTransferCommands(backend, std::span(&probe_range, 1),
                                      std::span(&mapping, 1),
                                      SparseTransfer::kReadback, 2));
  ASSERT_EQ(backend.readback[0], SparsePattern(6, 0));
  backend.ClearMappings(std::span(clears, 5));
  for (uint32_t i = 0; i < 4096 / sizeof(uint32_t); ++i) {
    backend.upload[i] = SparsePattern(7, i);
  }
  ExecuteSparseTransfer(
      backend, SparseTransferCommands(backend, std::span(&probe_range, 1),
                                      std::span(&mapping, 1),
                                      SparseTransfer::kUpload, 3));
  ExecuteSparseTransfer(
      backend, SparseTransferCommands(backend, std::span(&probe_range, 1),
                                      std::span(&mapping, 1),
                                      SparseTransfer::kReadback, 4));
  EXPECT_EQ(backend.readback[0], SparsePattern(7, 0));
  std::fprintf(stderr,
               "batched same-BO partial-clear prefix probe completed\n");
  backend.Release();
}

TEST_F(KfdSparseMappingInstanceTest,
       ComputeWritesRetainedPrefixAfterRuntimeSplitClear) {
  KfdSparseMappingBackend backend(AMDF_NATIVE_LIFETIME_INSTANCE);
  backend.SetComputeAql(true);
  if (!backend.Prepare()) {
    GTEST_SKIP() << "No KFD native AQL user queue supports lifetime "
                 << AMDF_NATIVE_LIFETIME_INSTANCE
                 << "; compute partial-clear prefix not tested";
  }
  backend.SetBackingByteLength(64ULL * 1024 * 1024);
  backend.Initialize(1, 4ULL * 1024 * 1024 * 1024, 4096);
  const uint64_t reservation_base = backend.reservation_addresses[0];
  constexpr uint64_t kMask = kSparseSlabByteLength - 1;
  constexpr uint64_t kTargetPhase1G = 0x3bd98000;
  const uint64_t aligned_offset =
      (kTargetPhase1G - (reservation_base & 0x3fffffffULL)) & 0x3fffffffULL;
  const uint64_t slot_base = reservation_base + aligned_offset;
  constexpr uint64_t kLength = 0xF7A000;
  const uint64_t prefix = kSparseSlabByteLength - (slot_base & kMask);
  KfdSparseMappingBackend::MappingUpdate maps[2] = {
      {0, slot_base, 0, prefix},
      {0, slot_base + prefix, prefix, kLength - prefix},
  };
  backend.ReplaceMappings(std::span(maps, 2));
  constexpr uint64_t kRetainedPrefix = 0xFE000;
  constexpr uint64_t kProbeOffset = kRetainedPrefix - 0xE000;
  // Verify the resident AQL fill kernel works before any clear.
  backend.BlitFill(slot_base + kProbeOffset, 4096, 0x12345678u, 1);
  backend.ClearRange(slot_base + kRetainedPrefix, kLength - kRetainedPrefix);
  // The next compute write targets the retained prefix near the clear edge.
  backend.BlitFill(slot_base + kProbeOffset, 4096, 0x9ABCDEF0u, 2);
  std::fprintf(stderr, "AQL retained prefix write completed after clear\n");
  SparseMapping mapping = {0, aligned_offset, 0};
  backend.Detach(std::span(&mapping, 1));
  backend.Release();
}

TEST_P(KfdSparseMappingTest,
       ComputeActiveWhilePartialClearSplitsRetainedFragment) {
  if (!std::getenv("LOOM_ACTIVE_CLEAR_REPRO")) {
    GTEST_SKIP() << "Set LOOM_ACTIVE_CLEAR_REPRO=1 to issue a partial clear "
                    "while active AQL compute is writing the retained prefix";
  }
  // The process-lifetime VM path (/0) reproduces the live fragment split;
  // the instance-lifetime control (/1) does not reproduce it in this harness.
  if (GetParam() != AMDF_NATIVE_LIFETIME_PROCESS) {
    GTEST_SKIP() << "Active partial-clear fault requires process lifetime";
  }
  KfdSparseMappingBackend backend(GetParam());
  backend.SetComputeAql(true);
  if (!backend.Prepare()) {
    GTEST_SKIP() << "No KFD native AQL user queue supports lifetime "
                 << AMDF_NATIVE_LIFETIME_INSTANCE
                 << "; active compute partial clear not tested";
  }
  backend.SetBackingByteLength(64ULL * 1024 * 1024);
  backend.Initialize(1, 4ULL * 1024 * 1024 * 1024, 4096);
  const uint64_t reservation_base = backend.reservation_addresses[0];
  constexpr uint64_t kMask = kSparseSlabByteLength - 1;
  constexpr uint64_t kTargetPhase1G = 0x3bd98000;
  const uint64_t aligned_offset =
      (kTargetPhase1G - (reservation_base & 0x3fffffffULL)) & 0x3fffffffULL;
  const uint64_t slot_base = reservation_base + aligned_offset;
  constexpr uint64_t kLength = 0xF7A000;
  const uint64_t prefix = kSparseSlabByteLength - (slot_base & kMask);
  KfdSparseMappingBackend::MappingUpdate maps[2] = {
      {0, slot_base, 0, prefix},
      {0, slot_base + prefix, prefix, kLength - prefix},
  };
  backend.ReplaceMappings(std::span(maps, 2));
  constexpr uint64_t kRetainedPrefix = 0xFE000;
  // Warm both the fragment translation and the compute path before the clear.
  backend.BlitFill(slot_base, kRetainedPrefix, 0x11111111u, 1);
  // Queue enough writes over the retained prefix to overlap a partial clear.
  backend.BlitFillMany(slot_base, kRetainedPrefix, 0x22222222u, 96);
  backend.ClearRange(slot_base + kRetainedPrefix, kLength - kRetainedPrefix);
  backend.WaitSignal();
  // A subsequent cold write near the split boundary must also resolve.
  backend.BlitFill(slot_base + kRetainedPrefix - 0xE000, 4096, 0x33333333u, 2);
  std::fprintf(stderr, "AQL active compute survived partial clear\n");
  SparseMapping mapping = {0, aligned_offset, 0};
  backend.Detach(std::span(&mapping, 1));
  backend.Release();
}

INSTANTIATE_TEST_SUITE_P(NativeLifetime, KfdSparseMappingTest,
                         ::testing::Values(AMDF_NATIVE_LIFETIME_PROCESS,
                                           AMDF_NATIVE_LIFETIME_INSTANCE));

}  // namespace
}  // namespace amdf::testing
