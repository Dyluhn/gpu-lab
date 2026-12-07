#!/usr/bin/env python3
"""
Generate synthetic two-rank TP2 decode step trace fixtures with analytical ground truths.

Supported Formats:
1. rocprofv3:
   - CSV format: kernel_trace.csv, memory_copy_trace.csv (timestamp units: nanoseconds)
   - JSON format: rocprofiler-sdk-tool results.json (timestamp units: nanoseconds)
2. torch.profiler / Kineto:
   - Chrome Trace Event Format JSON (timestamp units: microseconds)

The synthetic workload represents one decode step of a synthetic model with two ranks.
- Explicit rank-local clocks:
  * Rank 0 base: 10,000,000 ns (10,000 us)
  * Rank 1 base: 10,050,000 ns (10,050 us) (+50 us offset)
- Known kernel categories:
  * moe (expert_gemm_kernel)
  * dense_gemm (dense_gemm_up_proj)
  * attention (paged_attention_v2_kernel)
  * allreduce (allreduce_rccl_cross_device)
  * norm-elementwise (rms_norm_kernel)
  * copy-memset (expert_gather HtoD memory copy)
- Multi-stream overlap on Rank 1:
  * Compute Stream 1 runs dense_gemm [11,200, 12,200] us and expert_gemm [12,300, 14,300] us.
  * Async Copy Stream 2 runs expert_gather [11,800, 12,400] us.
  * Overlap duration: 500 us.
  * Busy time theorem: Union of occupied intervals = 4,750 us (strictly < sum of durations = 5,250 us).
"""

import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple


def union_intervals_us(intervals: List[Tuple[float, float]]) -> float:
    """Calculate the union of intervals in microseconds."""
    if not intervals:
        return 0.0
    sorted_ivs = sorted(intervals, key=lambda x: x[0])
    merged = [sorted_ivs[0]]
    for s, e in sorted_ivs[1:]:
        ls, le = merged[-1]
        if s <= le:
            merged[-1] = (ls, max(le, e))
        else:
            merged.append((s, e))
    return sum(e - s for s, e in merged)


def get_ground_truth() -> Dict[str, Any]:
    """Analytical ground truth metrics for synthetic two-rank decode step."""
    return {
        "schema_info": {
            "rocprofv3_csv": {
                "source": "AMD ROCm rocprofv3 --kernel-trace --memory-copy-trace --output-format csv",
                "timestamp_units": "nanoseconds (ns)",
                "fields": ["Start_Timestamp", "End_Timestamp", "Kernel_Name / Direction", "Stream_Id"],
            },
            "rocprofv3_json": {
                "source": "AMD ROCm rocprofiler-sdk JSON schema (TraceLens RocprofParser)",
                "timestamp_units": "nanoseconds (ns)",
                "root_key": "rocprofiler-sdk-tool",
            },
            "torch_profiler": {
                "source": "PyTorch Kineto / Chrome Trace Event Format (HTA & TraceLens PftraceParser)",
                "timestamp_units": "microseconds (us)",
                "root_key": "traceEvents",
            },
        },
        "ranks": {
            "0": {
                "rank": 0,
                "world_size": 2,
                "base_timestamp_ns": 10000000,
                "base_timestamp_us": 10000.0,
                "span_us": 4800.0,
                "span_ms": 4.8,
                "sum_duration_us": 4650.0,
                "busy_us": 4650.0,
                "busy_ms": 4.65,
                "overlap_us": 0.0,
                "idle_us": 150.0,
                "idle_ms": 0.15,
                "busy_pct": 4650.0 / 4800.0 * 100.0,  # 96.875%
                "categories_ms": {
                    "collective": 0.5,
                    "attention": 0.8,
                    "gemm": 1.0,
                    "copy-memset": 0.0,
                    "moe": 2.0,
                    "norm-elementwise": 0.35,
                },
                "events_count": 6,
            },
            "1": {
                "rank": 1,
                "world_size": 2,
                "base_timestamp_ns": 10050000,
                "base_timestamp_us": 10050.0,
                "rank_clock_offset_us": 50.0,
                "span_us": 4900.0,
                "span_ms": 4.9,
                "sum_duration_us": 5250.0,
                "busy_us": 4750.0,
                "busy_ms": 4.75,
                "overlap_us": 500.0,
                "overlap_details": {
                    "dense_gemm_overlap_us": 400.0,
                    "stream1_idle_stream2_active_us": 100.0,
                    "expert_gemm_overlap_us": 100.0,
                    "total_concurrent_us": 500.0,
                },
                "idle_us": 150.0,
                "idle_ms": 0.15,
                "busy_pct": 4750.0 / 4900.0 * 100.0,  # 96.9387755...%
                "categories_ms": {
                    "collective": 0.5,
                    "attention": 0.8,
                    "gemm": 1.0,
                    "copy-memset": 0.6,
                    "moe": 2.0,
                    "norm-elementwise": 0.35,
                },
                "events_count": 7,
            },
        },
    }


def generate_rocprof_csv(out_dir: Path):
    """Generate rocprofv3 CSV files for rank 0 and rank 1."""
    # Rank 0
    r0_dir = out_dir / "rocprof" / "rank0"
    r0_dir.mkdir(parents=True, exist_ok=True)

    with open(r0_dir / "kernel_trace.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["Start_Timestamp", "End_Timestamp", "Kernel_Name", "Stream_Id"])
        w.writerow([10000000, 10200000, "rms_norm_kernel", 1])
        w.writerow([10300000, 11100000, "paged_attention_v2_kernel", 1])
        w.writerow([11150000, 12150000, "dense_gemm_up_proj", 1])
        w.writerow([12150000, 14150000, "expert_gemm_kernel", 1])
        w.writerow([14150000, 14650000, "allreduce_rccl_cross_device", 1])
        w.writerow([14650000, 14800000, "rms_norm_kernel", 1])

    with open(r0_dir / "memory_copy_trace.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["Start_Timestamp", "End_Timestamp", "Direction", "Bytes", "Stream_Id"])
        # No copy on rank 0

    # Rank 1
    r1_dir = out_dir / "rocprof" / "rank1"
    r1_dir.mkdir(parents=True, exist_ok=True)

    with open(r1_dir / "kernel_trace.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["Start_Timestamp", "End_Timestamp", "Kernel_Name", "Stream_Id"])
        w.writerow([10050000, 10250000, "rms_norm_kernel", 1])
        w.writerow([10350000, 11150000, "paged_attention_v2_kernel", 1])
        w.writerow([11200000, 12200000, "dense_gemm_up_proj", 1])
        w.writerow([12300000, 14300000, "expert_gemm_kernel", 1])
        w.writerow([14300000, 14800000, "allreduce_rccl_cross_device", 1])
        w.writerow([14800000, 14950000, "rms_norm_kernel", 1])

    with open(r1_dir / "memory_copy_trace.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["Start_Timestamp", "End_Timestamp", "Direction", "Bytes", "Stream_Id"])
        w.writerow([11800000, 12400000, "expert_gather (HtoD)", 1048576, 2])


def generate_rocprof_json(out_dir: Path):
    """Generate rocprofiler-sdk JSON results for rank 0 and rank 1."""
    symbols = [
        {"kernel_id": 1, "kernel_name": "rms_norm_kernel", "formatted_kernel_name": "rms_norm_kernel", "truncated_kernel_name": "rms_norm_kernel"},
        {"kernel_id": 2, "kernel_name": "paged_attention_v2_kernel", "formatted_kernel_name": "paged_attention_v2_kernel", "truncated_kernel_name": "paged_attention_v2_kernel"},
        {"kernel_id": 3, "kernel_name": "dense_gemm_up_proj", "formatted_kernel_name": "dense_gemm_up_proj", "truncated_kernel_name": "dense_gemm_up_proj"},
        {"kernel_id": 4, "kernel_name": "expert_gemm_kernel", "formatted_kernel_name": "expert_gemm_kernel", "truncated_kernel_name": "expert_gemm_kernel"},
        {"kernel_id": 5, "kernel_name": "allreduce_rccl_cross_device", "formatted_kernel_name": "allreduce_rccl_cross_device", "truncated_kernel_name": "allreduce_rccl_cross_device"},
    ]

    # Rank 0 JSON
    r0_json = {
        "rocprofiler-sdk-tool": [
            {
                "metadata": {
                    "pid": 2000,
                    "init_time": 10000000,
                    "fini_time": 14800000,
                    "node": {"hostname": "fixture-host"},
                    "command": ["vllm", "serve", "fixture-model"],
                },
                "kernel_symbols": symbols,
                "buffer_records": {
                    "kernel_dispatch": [
                        {"start_timestamp": 10000000, "end_timestamp": 10200000, "stream_id": {"handle": 1}, "dispatch_info": {"kernel_id": 1, "dispatch_id": 1, "grid_size": {"x": 64, "y": 1, "z": 1}, "workgroup_size": {"x": 64, "y": 1, "z": 1}, "agent_id": {"handle": 10}}},
                        {"start_timestamp": 10300000, "end_timestamp": 11100000, "stream_id": {"handle": 1}, "dispatch_info": {"kernel_id": 2, "dispatch_id": 2, "grid_size": {"x": 128, "y": 1, "z": 1}, "workgroup_size": {"x": 256, "y": 1, "z": 1}, "agent_id": {"handle": 10}}},
                        {"start_timestamp": 11150000, "end_timestamp": 12150000, "stream_id": {"handle": 1}, "dispatch_info": {"kernel_id": 3, "dispatch_id": 3, "grid_size": {"x": 256, "y": 1, "z": 1}, "workgroup_size": {"x": 128, "y": 1, "z": 1}, "agent_id": {"handle": 10}}},
                        {"start_timestamp": 12150000, "end_timestamp": 14150000, "stream_id": {"handle": 1}, "dispatch_info": {"kernel_id": 4, "dispatch_id": 4, "grid_size": {"x": 512, "y": 1, "z": 1}, "workgroup_size": {"x": 256, "y": 1, "z": 1}, "agent_id": {"handle": 10}}},
                        {"start_timestamp": 14150000, "end_timestamp": 14650000, "stream_id": {"handle": 1}, "dispatch_info": {"kernel_id": 5, "dispatch_id": 5, "grid_size": {"x": 64, "y": 1, "z": 1}, "workgroup_size": {"x": 64, "y": 1, "z": 1}, "agent_id": {"handle": 10}}},
                        {"start_timestamp": 14650000, "end_timestamp": 14800000, "stream_id": {"handle": 1}, "dispatch_info": {"kernel_id": 1, "dispatch_id": 6, "grid_size": {"x": 64, "y": 1, "z": 1}, "workgroup_size": {"x": 64, "y": 1, "z": 1}, "agent_id": {"handle": 10}}},
                    ],
                    "memory_copy": [],
                    "hip_api": [],
                },
            }
        ]
    }

    # Rank 1 JSON
    r1_json = {
        "rocprofiler-sdk-tool": [
            {
                "metadata": {
                    "pid": 2001,
                    "init_time": 10050000,
                    "fini_time": 14950000,
                    "node": {"hostname": "fixture-host"},
                    "command": ["vllm", "serve", "fixture-model"],
                },
                "kernel_symbols": symbols,
                "buffer_records": {
                    "kernel_dispatch": [
                        {"start_timestamp": 10050000, "end_timestamp": 10250000, "stream_id": {"handle": 1}, "dispatch_info": {"kernel_id": 1, "dispatch_id": 1, "grid_size": {"x": 64, "y": 1, "z": 1}, "workgroup_size": {"x": 64, "y": 1, "z": 1}, "agent_id": {"handle": 11}}},
                        {"start_timestamp": 10350000, "end_timestamp": 11150000, "stream_id": {"handle": 1}, "dispatch_info": {"kernel_id": 2, "dispatch_id": 2, "grid_size": {"x": 128, "y": 1, "z": 1}, "workgroup_size": {"x": 256, "y": 1, "z": 1}, "agent_id": {"handle": 11}}},
                        {"start_timestamp": 11200000, "end_timestamp": 12200000, "stream_id": {"handle": 1}, "dispatch_info": {"kernel_id": 3, "dispatch_id": 3, "grid_size": {"x": 256, "y": 1, "z": 1}, "workgroup_size": {"x": 128, "y": 1, "z": 1}, "agent_id": {"handle": 11}}},
                        {"start_timestamp": 12300000, "end_timestamp": 14300000, "stream_id": {"handle": 1}, "dispatch_info": {"kernel_id": 4, "dispatch_id": 4, "grid_size": {"x": 512, "y": 1, "z": 1}, "workgroup_size": {"x": 256, "y": 1, "z": 1}, "agent_id": {"handle": 11}}},
                        {"start_timestamp": 14300000, "end_timestamp": 14800000, "stream_id": {"handle": 1}, "dispatch_info": {"kernel_id": 5, "dispatch_id": 5, "grid_size": {"x": 64, "y": 1, "z": 1}, "workgroup_size": {"x": 64, "y": 1, "z": 1}, "agent_id": {"handle": 11}}},
                        {"start_timestamp": 14800000, "end_timestamp": 14950000, "stream_id": {"handle": 1}, "dispatch_info": {"kernel_id": 1, "dispatch_id": 6, "grid_size": {"x": 64, "y": 1, "z": 1}, "workgroup_size": {"x": 64, "y": 1, "z": 1}, "agent_id": {"handle": 11}}},
                    ],
                    "memory_copy": [
                        {"start_timestamp": 11800000, "end_timestamp": 12400000, "kind": "h2d", "operation": "expert_gather", "stream_id": {"handle": 2}}
                    ],
                    "hip_api": [],
                },
            }
        ]
    }

    r0_dir = out_dir / "rocprof" / "rank0"
    r1_dir = out_dir / "rocprof" / "rank1"
    with open(r0_dir / "rank0_results.json", "w") as f:
        json.dump(r0_json, f, indent=2)
    with open(r1_dir / "rank1_results.json", "w") as f:
        json.dump(r1_json, f, indent=2)


def generate_torch_traces(out_dir: Path):
    """Generate PyTorch Kineto / Chrome trace JSONs for rank 0 and rank 1."""
    torch_dir = out_dir / "torch"
    torch_dir.mkdir(parents=True, exist_ok=True)

    events_r0 = [
        {"ph": "X", "cat": "cpu_op", "name": "ProfilerStep#1", "ts": 9500, "dur": 5500, "pid": 100, "tid": 1, "args": {}},
        {"ph": "X", "cat": "cpu_op", "name": "aten::rms_norm", "ts": 9800, "dur": 100, "pid": 100, "tid": 1, "args": {"correlation": 1}},
        {"ph": "X", "cat": "kernel", "name": "rms_norm_kernel", "ts": 10000, "dur": 200, "pid": 0, "tid": 1, "args": {"stream": 1, "correlation": 1, "device": 0}},
        {"ph": "X", "cat": "cpu_op", "name": "vllm::paged_attention_v2", "ts": 10100, "dur": 100, "pid": 100, "tid": 1, "args": {"correlation": 2}},
        {"ph": "X", "cat": "kernel", "name": "paged_attention_v2_kernel", "ts": 10300, "dur": 800, "pid": 0, "tid": 1, "args": {"stream": 1, "correlation": 2, "device": 0}},
        {"ph": "X", "cat": "cpu_op", "name": "aten::linear", "ts": 11000, "dur": 100, "pid": 100, "tid": 1, "args": {"correlation": 3}},
        {"ph": "X", "cat": "kernel", "name": "dense_gemm_up_proj", "ts": 11150, "dur": 1000, "pid": 0, "tid": 1, "args": {"stream": 1, "correlation": 3, "device": 0}},
        {"ph": "X", "cat": "cpu_op", "name": "ops::expert_gemm", "ts": 12000, "dur": 100, "pid": 100, "tid": 1, "args": {"correlation": 4}},
        {"ph": "X", "cat": "kernel", "name": "expert_gemm_kernel", "ts": 12150, "dur": 2000, "pid": 0, "tid": 1, "args": {"stream": 1, "correlation": 4, "device": 0}},
        {"ph": "X", "cat": "cpu_op", "name": "torch.distributed::all_reduce", "ts": 14000, "dur": 100, "pid": 100, "tid": 1, "args": {"correlation": 5}},
        {"ph": "X", "cat": "kernel", "name": "allreduce_rccl_cross_device", "ts": 14150, "dur": 500, "pid": 0, "tid": 1, "args": {"stream": 1, "correlation": 5, "device": 0}},
        {"ph": "X", "cat": "cpu_op", "name": "aten::rms_norm", "ts": 14500, "dur": 100, "pid": 100, "tid": 1, "args": {"correlation": 6}},
        {"ph": "X", "cat": "kernel", "name": "rms_norm_kernel", "ts": 14650, "dur": 150, "pid": 0, "tid": 1, "args": {"stream": 1, "correlation": 6, "device": 0}},
        {"ph": "X", "cat": "cpu_op", "name": "ProfilerStep#2", "ts": 15500, "dur": 5000, "pid": 100, "tid": 1, "args": {}},
    ]

    events_r1 = [
        {"ph": "X", "cat": "cpu_op", "name": "ProfilerStep#1", "ts": 9550, "dur": 5500, "pid": 100, "tid": 1, "args": {}},
        {"ph": "X", "cat": "cpu_op", "name": "aten::rms_norm", "ts": 9850, "dur": 100, "pid": 100, "tid": 1, "args": {"correlation": 1}},
        {"ph": "X", "cat": "kernel", "name": "rms_norm_kernel", "ts": 10050, "dur": 200, "pid": 0, "tid": 1, "args": {"stream": 1, "correlation": 1, "device": 1}},
        {"ph": "X", "cat": "cpu_op", "name": "vllm::paged_attention_v2", "ts": 10150, "dur": 100, "pid": 100, "tid": 1, "args": {"correlation": 2}},
        {"ph": "X", "cat": "kernel", "name": "paged_attention_v2_kernel", "ts": 10350, "dur": 800, "pid": 0, "tid": 1, "args": {"stream": 1, "correlation": 2, "device": 1}},
        {"ph": "X", "cat": "cpu_op", "name": "aten::linear", "ts": 11050, "dur": 100, "pid": 100, "tid": 1, "args": {"correlation": 3}},
        {"ph": "X", "cat": "kernel", "name": "dense_gemm_up_proj", "ts": 11200, "dur": 1000, "pid": 0, "tid": 1, "args": {"stream": 1, "correlation": 3, "device": 1}},
        {"ph": "X", "cat": "cpu_op", "name": "vllm::expert_gather", "ts": 11700, "dur": 100, "pid": 100, "tid": 1, "args": {"correlation": 7}},
        {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy HtoD (expert_gather)", "ts": 11800, "dur": 600, "pid": 0, "tid": 2, "args": {"stream": 2, "correlation": 7, "device": 1, "kind": "HtoD", "bytes": 1048576}},
        {"ph": "X", "cat": "cpu_op", "name": "ops::expert_gemm", "ts": 12200, "dur": 100, "pid": 100, "tid": 1, "args": {"correlation": 4}},
        {"ph": "X", "cat": "kernel", "name": "expert_gemm_kernel", "ts": 12300, "dur": 2000, "pid": 0, "tid": 1, "args": {"stream": 1, "correlation": 4, "device": 1}},
        {"ph": "X", "cat": "cpu_op", "name": "torch.distributed::all_reduce", "ts": 14200, "dur": 100, "pid": 100, "tid": 1, "args": {"correlation": 5}},
        {"ph": "X", "cat": "kernel", "name": "allreduce_rccl_cross_device", "ts": 14300, "dur": 500, "pid": 0, "tid": 1, "args": {"stream": 1, "correlation": 5, "device": 1}},
        {"ph": "X", "cat": "cpu_op", "name": "aten::rms_norm", "ts": 14700, "dur": 100, "pid": 100, "tid": 1, "args": {"correlation": 6}},
        {"ph": "X", "cat": "kernel", "name": "rms_norm_kernel", "ts": 14800, "dur": 150, "pid": 0, "tid": 1, "args": {"stream": 1, "correlation": 6, "device": 1}},
        {"ph": "X", "cat": "cpu_op", "name": "ProfilerStep#2", "ts": 15550, "dur": 5000, "pid": 100, "tid": 1, "args": {}},
    ]

    trace_r0 = {
        "schemaVersion": 1,
        "deviceProperties": [{"id": 0, "name": "AMD Radeon RX 9070 XT", "totalGlobalMem": 17163091968}],
        "distributedInfo": {"rank": 0, "world_size": 2},
        "traceEvents": events_r0,
    }

    trace_r1 = {
        "schemaVersion": 1,
        "deviceProperties": [{"id": 1, "name": "AMD Radeon RX 9070 XT", "totalGlobalMem": 17163091968}],
        "distributedInfo": {"rank": 1, "world_size": 2},
        "traceEvents": events_r1,
    }

    with open(torch_dir / "rank0_trace.json", "w") as f:
        json.dump(trace_r0, f, indent=2)
    with open(torch_dir / "rank1_trace.json", "w") as f:
        json.dump(trace_r1, f, indent=2)


def main():
    root = Path(__file__).resolve().parent
    fixtures_dir = root / "fixtures"
    fixtures_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating trace fixtures in {fixtures_dir}...")
    generate_rocprof_csv(fixtures_dir)
    generate_rocprof_json(fixtures_dir)
    generate_torch_traces(fixtures_dir)

    gt = get_ground_truth()
    with open(fixtures_dir / "expected_answers.json", "w") as f:
        json.dump(gt, f, indent=2)

    print("Successfully generated:")
    print(" - rocprof/rank0/kernel_trace.csv, memory_copy_trace.csv, rank0_results.json")
    print(" - rocprof/rank1/kernel_trace.csv, memory_copy_trace.csv, rank1_results.json")
    print(" - torch/rank0_trace.json, rank1_trace.json")
    print(" - expected_answers.json")


if __name__ == "__main__":
    main()
