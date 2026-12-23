// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Modified by Hygon Information Technology Co., Ltd., 2026.

/* Copyright 2026 The OpenXLA Authors.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
    http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

// amd_smi backend for the SMI queries declared in smi_util.h. Compiled in
// from ROCm 7.13 on; smi_util_rocm_smi.cc takes its place below that.

#include <cstdint>
#include <limits>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "rocm/include/amd_smi/amdsmi.h"
#include "xla/stream_executor/rocm/smi_util.h"
#include "xla/tsl/platform/logging.h"

namespace stream_executor::gpu {
namespace {

amdsmi_processor_handle ToProcessorHandle(SmiDeviceHandle device) {
  return reinterpret_cast<amdsmi_processor_handle>(device.value);
}

SmiDeviceHandle ToDeviceHandle(amdsmi_processor_handle processor) {
  return SmiDeviceHandle{reinterpret_cast<uintptr_t>(processor)};
}

absl::Status SmiError(absl::string_view api, amdsmi_status_t status) {
  const char* err_str = nullptr;
  amdsmi_status_code_to_string(status, &err_str);
  return absl::InternalError(
      absl::StrCat(api, " failed: ", err_str ? err_str : "unknown error"));
}

amdsmi_status_t InitLibrary() {
  amdsmi_status_t status = amdsmi_init(AMDSMI_INIT_AMD_GPUS);
  if (status == AMDSMI_STATUS_SUCCESS) {
#if XLA_ROCM_ENABLE_HCU
    VLOG(1) << "SMI device queries go through hy_smi.";
#else
    VLOG(1) << "SMI device queries go through amd_smi.";
#endif
  }
  return status;
}

}  // namespace

absl::Status InitSmi() {
  // Caching the raw status, not an absl::Status, keeps this a plain static.
  static const amdsmi_status_t status = InitLibrary();
#if XLA_ROCM_ENABLE_HCU
  if (status != AMDSMI_STATUS_SUCCESS) return SmiError("hysmi_init", status);
#else
  if (status != AMDSMI_STATUS_SUCCESS) return SmiError("amdsmi_init", status);
#endif
  return absl::OkStatus();
}

absl::StatusOr<std::vector<SmiDeviceHandle>> EnumerateDevices() {
  uint32_t num_sockets = 0;
  if (amdsmi_status_t status = amdsmi_get_socket_handles(&num_sockets, nullptr);
      status != AMDSMI_STATUS_SUCCESS) {
#if XLA_ROCM_ENABLE_HCU
    return SmiError("hysmi_get_socket_handles", status);
#else
    return SmiError("amdsmi_get_socket_handles", status);
#endif
  }

  if (num_sockets == 0) return std::vector<SmiDeviceHandle>();

  std::vector<amdsmi_socket_handle> sockets(num_sockets);
  if (amdsmi_status_t status =
          amdsmi_get_socket_handles(&num_sockets, sockets.data());
      status != AMDSMI_STATUS_SUCCESS) {
#if XLA_ROCM_ENABLE_HCU
    return SmiError("hysmi_get_socket_handles", status);
#else
    return SmiError("amdsmi_get_socket_handles", status);
#endif
  }

  // A socket that cannot be read is skipped rather than failing the whole
  // enumeration, so the other GPUs still get described.
  std::vector<SmiDeviceHandle> devices;
  for (amdsmi_socket_handle socket : sockets) {
    uint32_t num_processors = 0;
    if (amdsmi_status_t status =
            amdsmi_get_processor_handles(socket, &num_processors, nullptr);
        status != AMDSMI_STATUS_SUCCESS) {
#if XLA_ROCM_ENABLE_HCU
      VLOG(2) << "Skipping socket: "
              << SmiError("hysmi_get_processor_handles", status).message();
#else
      VLOG(2) << "Skipping socket: "
              << SmiError("amdsmi_get_processor_handles", status).message();
#endif
      continue;
    }
    if (num_processors == 0) continue;

    std::vector<amdsmi_processor_handle> processors(num_processors);
    if (amdsmi_status_t status = amdsmi_get_processor_handles(
            socket, &num_processors, processors.data());
        status != AMDSMI_STATUS_SUCCESS) {
#if XLA_ROCM_ENABLE_HCU
      VLOG(2) << "Skipping socket: "
              << SmiError("hysmi_get_processor_handles", status).message();
#else
      VLOG(2) << "Skipping socket: "
              << SmiError("amdsmi_get_processor_handles", status).message();
#endif
      continue;
    }

    // amdsmi_init(AMDSMI_INIT_AMD_GPUS) already restricts enumeration to
    // sockets holding AMD GPUs, but a socket can still expose processors that
    // are not GPUs, so filter by type.
    for (amdsmi_processor_handle processor : processors) {
      processor_type_t type = AMDSMI_PROCESSOR_TYPE_UNKNOWN;
      if (amdsmi_get_processor_type(processor, &type) ==
              AMDSMI_STATUS_SUCCESS &&
          type == AMDSMI_PROCESSOR_TYPE_AMD_GPU) {
        devices.push_back(ToDeviceHandle(processor));
      }
    }
  }

  return devices;
}

absl::StatusOr<SmiDeviceHandle> FindDevice(const BdfComponents& target_bdf) {
  amdsmi_bdf_t bdf = {};
  bdf.bdf.domain_number = target_bdf.domain;
  bdf.bdf.bus_number = target_bdf.bus;
  bdf.bdf.device_number = target_bdf.device;
  bdf.bdf.function_number = target_bdf.function;

  amdsmi_processor_handle handle = nullptr;
  amdsmi_status_t status = amdsmi_get_processor_handle_from_bdf(bdf, &handle);
  if (status == AMDSMI_STATUS_NOT_FOUND || handle == nullptr) {
#if XLA_ROCM_ENABLE_HCU
    return absl::NotFoundError(
        absl::StrFormat("hy_smi exposes no device with BDF %04x:%02x:%02x.%x",
                        target_bdf.domain, target_bdf.bus, target_bdf.device,
                        target_bdf.function));
#else
    return absl::NotFoundError(
        absl::StrFormat("amd_smi exposes no device with BDF %04x:%02x:%02x.%x",
                        target_bdf.domain, target_bdf.bus, target_bdf.device,
                        target_bdf.function));
#endif
  }
  if (status != AMDSMI_STATUS_SUCCESS) {
#if XLA_ROCM_ENABLE_HCU
    return SmiError("hysmi_get_processor_handle_from_bdf", status);
#else
    return SmiError("amdsmi_get_processor_handle_from_bdf", status);
#endif
  }

  return ToDeviceHandle(handle);
}

absl::StatusOr<PcieLinkStatus> QueryPcieLinkStatus(SmiDeviceHandle device) {
  amdsmi_pcie_info_t pcie_info = {};
  if (amdsmi_status_t status =
          amdsmi_get_pcie_info(ToProcessorHandle(device), &pcie_info);
      status != AMDSMI_STATUS_SUCCESS) {
#if XLA_ROCM_ENABLE_HCU
    return SmiError("hysmi_get_pcie_info", status);
#else
    return SmiError("amdsmi_get_pcie_info", status);
#endif
  }

  // amdsmi.h documents pcie_metric.pcie_speed as "current PCIe speed in MT/s",
  // so no scaling here, unlike rocm_smi's 0.1 GT/s field.
  return PcieLinkStatus{pcie_info.pcie_metric.pcie_speed,
                        pcie_info.pcie_metric.pcie_width};
}

absl::StatusOr<uint64_t> QueryPeakMemoryBandwidthGbps(SmiDeviceHandle device) {
  amdsmi_gpu_metrics_t gpu_metrics = {};
  if (amdsmi_status_t status =
          amdsmi_get_gpu_metrics_info(ToProcessorHandle(device), &gpu_metrics);
      status != AMDSMI_STATUS_SUCCESS) {
#if XLA_ROCM_ENABLE_HCU
    return SmiError("hysmi_get_gpu_metrics_info", status);
#else
    return SmiError("amdsmi_get_gpu_metrics_info", status);
#endif
  }

  // Firmware that does not populate this leaves the all ones sentinel behind.
  uint64_t gbps = gpu_metrics.vram_max_bandwidth;
  if (gbps == 0 || gbps == std::numeric_limits<uint64_t>::max()) {
#if XLA_ROCM_ENABLE_HCU
    return absl::UnavailableError(absl::StrCat(
        "hy_smi gpu_metrics reports no peak VRAM bandwidth (got ", gbps, ")"));
#else
    return absl::UnavailableError(absl::StrCat(
        "amd_smi gpu_metrics reports no peak VRAM bandwidth (got ", gbps, ")"));
#endif
  }
  return gbps;
}

absl::StatusOr<uint64_t> QueryHiveId(SmiDeviceHandle device) {
  amdsmi_xgmi_info_t xgmi_info = {};
  if (amdsmi_status_t status =
          amdsmi_get_xgmi_info(ToProcessorHandle(device), &xgmi_info);
      status != AMDSMI_STATUS_SUCCESS) {
#if XLA_ROCM_ENABLE_HCU
    return SmiError("hysmi_get_hsl_info", status);
#else
    return SmiError("amdsmi_get_xgmi_info", status);
#endif
  }
  return xgmi_info.xgmi_hive_id;
}

absl::StatusOr<bool> IsXgmiPeer(SmiDeviceHandle src, SmiDeviceHandle dst) {
  // The API rejects a null hops pointer; only the link type is used.
  uint64_t hops = 0;
  amdsmi_link_type_t link_type = AMDSMI_LINK_TYPE_UNKNOWN;
  if (amdsmi_status_t status = amdsmi_topo_get_link_type(
          ToProcessorHandle(src), ToProcessorHandle(dst), &hops, &link_type);
      status != AMDSMI_STATUS_SUCCESS) {
#if XLA_ROCM_ENABLE_HCU
    return SmiError("hysmi_topo_get_link_type", status);
#else
    return SmiError("amdsmi_topo_get_link_type", status);
#endif
  }
  return link_type == AMDSMI_LINK_TYPE_XGMI;
}

}  // namespace stream_executor::gpu
