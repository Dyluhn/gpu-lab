---
name: uprof-mcp
description: Model Context Protocol (MCP) server for x86 CPU performance profiling and hotspot analysis using AMD uProf.
---

# AMD uProf MCP: CPU Performance Profiling

Enables LLMs to profile x86 CPU applications and executables to identify performance hotspots, top CPU-consuming functions, and call graphs through AMD uProf.

## Capabilities

- **`uprof-profiler-mcp`**:
  - Profiles host CPU executables using event-based sampling.
  - Generates detailed hotspot analysis reports identifying top function bottlenecks.
  - Accepts arbitrary CLI arguments for target executables.

## Prerequisites & Installation

- **Host CLI Requirement**:
  Requires `AMDuProfCLI` from AMD uProf (e.g. `/opt/AMDuProf_5.3-521/bin/AMDuProfCLI` or user path).
  The CLI path can be specified via the `INTELLIKIT_UPROF_CLI` environment variable.
- **Kernel Permissions**:
  Requires Linux `perf_events` access (`/proc/sys/kernel/perf_event_paranoid <= 2`).
- **Download Status**:
  AMD uProf package (~150 MB compressed, ~450 MB uncompressed) is not installed by default and requires user download approval before running live CPU profile collections.

## Entrypoint Execution
```bash
INTELLIKIT_UPROF_CLI=/path/to/AMDuProfCLI ${GPU_LAB_VENV}/bin/uprof-profiler-mcp
```
