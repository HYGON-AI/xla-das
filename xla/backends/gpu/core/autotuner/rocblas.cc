// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Modified by Hygon Information Technology Co., Ltd., 2026.

/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/backends/gpu/core/autotuner/rocblas.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xla/autotuning.pb.h"
#include "xla/core/autotuner/codegen_backend.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/backends/gpu/libraries/cublas/cublas_support_utils.h"
#include "xla/backends/gpu/libraries/cublas/gemm_config.h"
#include "xla/shape.h"
#include "xla/shape_layout.h"
#include "xla/stream_executor/blas.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu/gpu_blas_lt.h"
#include "xla/stream_executor/stream_executor_memory_allocator.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

namespace se = ::stream_executor;

absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>>
RocblasBackend::GetSupportedConfigs(const HloInstruction& instr) {
  if (!IsSupported(instr)) {
    return std::vector<std::unique_ptr<BackendConfig>>();
  }

  if (ShouldUseHipblasLt(instr)) {
    std::vector<std::unique_ptr<BackendConfig>> configs;
    auto config = std::make_unique<BackendConfig>();
    config->mutable_gemm()->set_algorithm(0);
    configs.push_back(std::move(config));
    return configs;
  }

  if (stream_executor() == nullptr) {
    return absl::InvalidArgumentError(
        "RocblasBackend cannot enumerate configs in deviceless mode.");
  }

  std::unique_ptr<se::DeviceAddressAllocator> allocator =
      std::make_unique<stream_executor::StreamExecutorAddressAllocator>(
          stream_executor());
  TF_ASSIGN_OR_RETURN(
      se::Stream * stream,
      allocator->GetStream(stream_executor()->device_ordinal()));

  // We use GemmConfig::For with GemmBackendConfig as a fallback because
  // Matmul_utils.cc relies on backend config to determine gemm contracting
  // dimensions.
  GemmBackendConfig backend_config;
  backend_config =
      instr.backend_config<GpuBackendConfig>()->gemm_backend_config();

  // rocBLAS cannot always enumerate solutions (e.g. it does not support the
  // requested compute type, such as TF32). In that case keep the GEMM on the
  // default algorithm instead of failing the compilation.
  auto default_only_configs = [] {
    std::vector<std::unique_ptr<BackendConfig>> configs;
    auto config = std::make_unique<BackendConfig>();
    config->mutable_gemm()->set_algorithm(se::blas::kDefaultAlgorithm);
    configs.push_back(std::move(config));
    return configs;
  };

  auto gemm_config_or =
      GemmConfig::For(&instr, backend_config,
                      target_config().device_description.gpu_compute_capability());
  if (!gemm_config_or.ok()) {
    VLOG(1) << "RocblasBackend: cannot analyze GEMM, falling back to the "
               "default algorithm: "
            << gemm_config_or.status();
    return default_only_configs();
  }
  GemmConfig gemm_config = *std::move(gemm_config_or);

  auto create_matrix_desc = [](const se::gpu::MatrixLayout& layout)
      -> absl::StatusOr<se::gpu::MatrixDescriptor> {
    TF_ASSIGN_OR_RETURN(se::blas::DataType type,
                        se::gpu::AsBlasDataType(layout.dtype));
    return se::gpu::MatrixDescriptor{
        /*data=*/se::DeviceAddressBase(), layout.leading_dim_stride,
        layout.batch_stride, type,
        // BLAS is column-major by default.
        (layout.order == se::gpu::MatrixLayout::Order::kColumnMajor
             ? se::blas::Transpose::kNoTranspose
             : se::blas::Transpose::kTranspose)};
  };

  TF_ASSIGN_OR_RETURN(se::gpu::MatrixDescriptor lhs_desc,
                      create_matrix_desc(gemm_config.lhs_layout));
  TF_ASSIGN_OR_RETURN(se::gpu::MatrixDescriptor rhs_desc,
                      create_matrix_desc(gemm_config.rhs_layout));
  TF_ASSIGN_OR_RETURN(se::gpu::MatrixDescriptor output_desc_base,
                      create_matrix_desc(gemm_config.output_layout));

  se::gpu::OutputMatrixDescriptor out_desc(std::move(output_desc_base));
  out_desc.batch_size = gemm_config.output_layout.batch_size;
  out_desc.m = gemm_config.output_layout.num_rows;
  out_desc.n = gemm_config.output_layout.num_cols;
  out_desc.k = gemm_config.lhs_layout.num_cols;
  TF_ASSIGN_OR_RETURN(
      out_desc.compute_type,
      se::gpu::GetBlasComputationType(
          gemm_config.precision_algorithm, gemm_config.lhs_layout.dtype,
          gemm_config.output_layout.dtype, gemm_config.compute_precision,
          target_config().device_description.gpu_compute_capability()));

  se::blas::BlasSupport* blas = stream_executor()->AsBlas();
  if (blas == nullptr) {
    return absl::InternalError("Failed to get BLAS support.");
  }
  std::vector<se::blas::AlgorithmType> algorithms;

  blas->GetBlasGemmAlgorithms(stream, lhs_desc, rhs_desc, &out_desc,
                              &gemm_config.alpha, &gemm_config.beta,
                              &algorithms);
  if (algorithms.empty()) {
    VLOG(1) << "RocblasBackend: rocBLAS reported no solutions, falling back "
               "to the default algorithm";
    return default_only_configs();
  }
  // Nonpositive limits intentionally keep all rocBLAS candidates for tuning.
  const int64_t max_algorithms = debug_options().xla_gpu_blas_max_algorithms();
  if (max_algorithms > 0 &&
      algorithms.size() > static_cast<size_t>(max_algorithms)) {
    algorithms.resize(static_cast<size_t>(max_algorithms));
  }

  std::vector<std::unique_ptr<BackendConfig>> configs;
  configs.reserve(algorithms.size());
  for (se::blas::AlgorithmType algorithm : algorithms) {
    auto config = std::make_unique<BackendConfig>();
    config->mutable_gemm()->set_algorithm(algorithm);
    configs.push_back(std::move(config));
  }
  return configs;
}

absl::StatusOr<std::unique_ptr<BackendConfig>> RocblasBackend::GetDefaultConfig(
    const HloInstruction& instr) {
  if (!IsSupported(instr)) {
    return absl::InvalidArgumentError(
        "RocblasBackend does not support this instruction.");
  }
  auto config = std::make_unique<BackendConfig>();
  config->mutable_gemm()->set_algorithm(
      ShouldUseHipblasLt(instr) ? 0 : se::blas::kDefaultAlgorithm);
  return config;
}

absl::Status RocblasBackend::ApplyConfig(HloInstruction& instr,
                                         const BackendConfig& config) {
  if (!config.has_gemm()) {
    return absl::InvalidArgumentError(
        "Expected GemmKey config for RocblasBackend.");
  }
  AutotuneResult::GemmKey gemm_key = config.gemm();
  if (ShouldUseHipblasLt(instr) && gemm_key.algorithm() == -1) {
    gemm_key.set_algorithm(0);
  }
  TF_ASSIGN_OR_RETURN(GpuBackendConfig gpu_config,
                      instr.backend_config<GpuBackendConfig>());
  GemmBackendConfig& backend_config = *gpu_config.mutable_gemm_backend_config();
  backend_config.set_selected_algorithm(gemm_key.algorithm());
  backend_config.set_autotune_workspace_size(
      gemm_key.autotune_workspace_size());
  TF_RETURN_IF_ERROR(instr.set_backend_config(std::move(gpu_config)));

  if (instr.shape().IsTuple() && !instr.shape().tuple_shapes().empty()) {
    Shape* workspace_shape = instr.mutable_shape()->mutable_tuple_shapes(
        instr.shape().tuple_shapes().size() - 1);
    if (workspace_shape->element_type() == S8 &&
        workspace_shape->dimensions().size() == 1) {
      workspace_shape->set_dimensions(0, gemm_key.autotune_workspace_size());
      if (HloModule* module = instr.GetModule()) {
        if (module->entry_computation() &&
            module->entry_computation()->root_instruction() == &instr) {
          *module->mutable_entry_computation_layout()->mutable_result_layout() =
              ShapeLayout(instr.shape());
        }
      }
    }
  }

  return absl::OkStatus();
}

bool RocblasBackend::IsSupported(const HloInstruction& instr) {
  return IsLegacyCublasMatmul(instr) || ShouldUseHipblasLt(instr);
}

bool RocblasBackend::ShouldUseHipblasLt(const HloInstruction& instr) {
  return fp8_lt_fallback_ && IsCublasLtMatmulF8(instr);
}

}  // namespace gpu
}  // namespace xla
