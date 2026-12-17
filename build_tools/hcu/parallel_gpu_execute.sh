#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
#
# Bazel --run_under wrapper: pins one test to one HCU taken from HIP_VISIBLE_DEVICES,
# or from rocminfo when that is unset; concurrency comes from --local_test_jobs.
#
#   TF_TESTS_PER_GPU         tests allowed per card (default 8)
#   HCU_DEVICE_WAIT_SECONDS  wait for the first device (default 60)
#   HCU_LOCK_WAIT_SECONDS    wait for a free card (default 600)
#   HCU_LOCK_RETRY_SECONDS   sleep between lock scans (default 2)

TF_TESTS_PER_GPU=${TF_TESTS_PER_GPU:-8}
DEVICE_WAIT_SECONDS=${HCU_DEVICE_WAIT_SECONDS:-60}
LOCK_WAIT_SECONDS=${HCU_LOCK_WAIT_SECONDS:-600}
LOCK_RETRY_SECONDS=${HCU_LOCK_RETRY_SECONDS:-2}

# HIP wants "2,3", CIsmi and k8s may print "2 3"; accept both.
DEVICES=()
if [[ -n "${HIP_VISIBLE_DEVICES:-}" ]]; then
  while IFS= read -r device; do
    [[ -n "$device" ]] && DEVICES+=("$device")
  done < <(printf '%s\n' "$HIP_VISIBLE_DEVICES" | tr -s ',[:space:]' '\n')
  if [[ -n "${ROCR_VISIBLE_DEVICES:-}" ]]; then
    echo "WARNING: both HIP_VISIBLE_DEVICES and ROCR_VISIBLE_DEVICES are set;" >&2
    echo "         the HIP ids are then resolved inside the ROCR-filtered set." >&2
  fi
  echo "Device set from HIP_VISIBLE_DEVICES: ${DEVICES[*]}" >&2

  for device in "${DEVICES[@]}"; do
    if [[ ! "$device" =~ ^[0-9]+$ ]]; then
      echo "ERROR: cannot parse HIP_VISIBLE_DEVICES='${HIP_VISIBLE_DEVICES}' (bad entry '${device}')." >&2
      echo "         HIP takes card indices only; a GPU uuid is rejected by the runtime here." >&2
      exit 1
    fi
  done
else
  if [[ -z "$ROCMINFO" || ! -x "$ROCMINFO" ]]; then
    for candidate in "${ROCM_PATH:-/opt/dtk}/bin/rocminfo" "/opt/dtk/bin/rocminfo"; do
      if [[ -x "$candidate" ]]; then
        ROCMINFO="$candidate"
        break
      fi
    done
  fi

  if [[ -z "$ROCMINFO" || ! -x "$ROCMINFO" ]]; then
    echo "ERROR: cannot locate rocminfo (looked in runfiles and \${ROCM_PATH:-/opt/dtk}/bin)." >&2
    echo "Refusing to run: without a device count, tests would run unlocked and share one HCU." >&2
    exit 1
  fi

  # The driver may enumerate the cards a few seconds after the container starts.
  device_deadline=$((SECONDS + DEVICE_WAIT_SECONDS))
  device_count=0
  while :; do
    device_count=$("$ROCMINFO" 2>/dev/null | grep -c "Name: *gfx" || true)
    [[ "$device_count" =~ ^[0-9]+$ ]] || device_count=0
    ((device_count > 0)) && break
    if ((SECONDS >= device_deadline)); then
      echo "ERROR: ${ROCMINFO} reports no HCU device after ${DEVICE_WAIT_SECONDS}s." >&2
      echo "Refusing to run: without a device count, tests would run unlocked and share one HCU." >&2
      exit 1
    fi
    echo "WARNING: no HCU device reported yet, retrying in ${LOCK_RETRY_SECONDS}s" \
      "(waited ${DEVICE_WAIT_SECONDS}s at most)." >&2
    sleep "$LOCK_RETRY_SECONDS"
  done
  for ((i = 0; i < device_count; i++)); do
    DEVICES+=("$i")
  done
fi

# A smaller TF_GPU_COUNT is the caller's verified cap on the device list.
requested_gpu_count=${TF_GPU_COUNT:-}
TF_GPU_COUNT=${#DEVICES[@]}
if [[ -n "$requested_gpu_count" && "$requested_gpu_count" != "$TF_GPU_COUNT" ]]; then
  if [[ "$requested_gpu_count" =~ ^[0-9]+$ ]] && ((requested_gpu_count < TF_GPU_COUNT)); then
    echo "WARNING: TF_GPU_COUNT=${requested_gpu_count} is smaller than the" \
      "${TF_GPU_COUNT} usable device(s) (${DEVICES[*]}); using the first ${requested_gpu_count}." >&2
    DEVICES=("${DEVICES[@]:0:requested_gpu_count}")
    TF_GPU_COUNT=$requested_gpu_count
  else
    echo "WARNING: TF_GPU_COUNT=${requested_gpu_count} disagrees with the" \
      "${TF_GPU_COUNT} usable device(s) (${DEVICES[*]}); using ${TF_GPU_COUNT}." >&2
  fi
fi

export TF_PER_DEVICE_MEMORY_LIMIT_MB=${TF_PER_DEVICE_MEMORY_LIMIT_MB:-4096}

# This function is used below in rlocation to check that a path is absolute
function is_absolute {
  [[ "$1" = /* ]] || [[ "$1" =~ ^[a-zA-Z]:[/\\].* ]]
}

RUNFILES_MANIFEST_FILE="${TEST_SRCDIR}/MANIFEST"
function rlocation() {
  if is_absolute "$1" ; then
    # If the file path is already fully specified, simply return it.
    echo "$1"
  elif [[ -e "$TEST_SRCDIR/$1" ]]; then
    # If the file exists in the $TEST_SRCDIR then just use it.
    echo "$TEST_SRCDIR/$1"
  elif [[ -e "$RUNFILES_MANIFEST_FILE" ]]; then
    # If a runfiles manifest file exists then use it.
    grep "^$1 " "$RUNFILES_MANIFEST_FILE" | sed 's/[^ ]* //'
  fi
}

TEST_BINARY="$(rlocation "$TEST_WORKSPACE"/"${1#./}")"
shift

mkdir -p /var/lock || {
  echo "ERROR: cannot create /var/lock, tests would run unlocked." >&2
  exit 1
}

# One lock per card, so jobs sharing /var/lock never block on cards they do not own.
lock_start=$SECONDS
last_report=$SECONDS
attempt=0
while :; do
  attempt=$((attempt + 1))
  for j in $(seq 0 $((TF_TESTS_PER_GPU-1))); do
    for i in $(seq 0 $((TF_GPU_COUNT-1))); do
      device=${DEVICES[$i]}
      lock_key=${device//[^A-Za-z0-9]/_}
      lock_file="/var/lock/gpulock${lock_key}_${j}"
      exec {lock_fd}>"$lock_file" || {
        echo "ERROR: cannot open lock file ${lock_file}." >&2
        exit 1
      }
      if flock -n "$lock_fd";
      then
        (
          export HIP_VISIBLE_DEVICES="$device"
          export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$device}"
          echo "Running test $TEST_BINARY $* on HCU $HIP_VISIBLE_DEVICES (lock ${lock_file})"
          "$TEST_BINARY" "$@"
        )
        return_code=$?
        flock -u "$lock_fd"
        exec {lock_fd}>&-
        exit $return_code
      fi
      exec {lock_fd}>&-
    done
  done

  if ((SECONDS - lock_start >= LOCK_WAIT_SECONDS)); then
    echo "ERROR: no free HCU in ${LOCK_WAIT_SECONDS}s for the test $*:" \
      "$((TF_GPU_COUNT * TF_TESTS_PER_GPU)) slot(s) on card(s) ${DEVICES[*]} are all busy." >&2
    exit 1
  fi
  if ((attempt == 1 || SECONDS - last_report >= 30)); then
    echo "All $((TF_GPU_COUNT * TF_TESTS_PER_GPU)) HCU slot(s) on card(s) ${DEVICES[*]} are busy," \
      "waiting up to ${LOCK_WAIT_SECONDS}s (scan #${attempt}, waited $((SECONDS - lock_start))s)." >&2
    last_report=$SECONDS
  fi
  sleep "$LOCK_RETRY_SECONDS"
done
