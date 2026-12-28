# xla-das 构建指导

> [!IMPORTANT]
> **xla-das** 是面向 DAS 架构的 xla 下游适配发行版，
> 基于 [ROCm/xla](https://github.com/ROCm/xla) 的 `e64e58afaf8b489d66e49de0c937a356f9d04c93` 基线构建并集成 DAS 支持。
> 
> 本项目不是 xla 官方发行版，而是基于 [ROCm/xla](https://github.com/ROCm/xla) 二次开发；ROCm xla 源自 [openxla/xla](https://github.com/openxla/xla) 二次开发。

## 运行与工具链依赖

| 依赖名称 | 依赖版本 | 说明 |
| - | - | - |
| Ubuntu / Rocky | >= 20.04 / >= 8.5 | x86_64，仅支持 Linux |
| DTK | >= 26.10 | 提供 HIP / hipBLASLt / MIOpen 等运行时，默认安装于 `/opt/dtk` |
| aillvm | >= 22 | 提供优化的 llvm，默认安装于 `/opt/dtk/aillvm` |
| Python | 3.11 / 3.12 | 默认 3.11，依赖锁定见 `requirements_lock_3_11.txt` / `requirements_lock_3_12.txt` |
| Bazel | 8.8.2 | 见 `.bazelversion`，建议使用 bazelisk 自动匹配版本 |

## 支持的 HCU 目标

`gfx906`、`gfx926`、`gfx928`、`gfx936`、`gfx938`、`gfx92a`。

HCU CI 脚本默认构建上述目标。若 DTK 同时提供 `gfx946` 设备位码和支持该架构的 rocPRIM 头文件，脚本还会构建 `gfx946`。可通过 `TF_ROCM_AMDGPU_TARGETS` 指定目标。

## 构建指导

本项目不单独构建，而是在 jax 中一并构建，[jax 构建指导](https://github.com/HYGON-AI/jax-das/blob/main/docs/das/BUILDING.md)。

## 已知问题

暂无
