---
name: rocm-mcp
description: Model Context Protocol (MCP) server suite for AMD ROCm development, HIP compilation, documentation retrieval, and system topology inspection.
---

# ROCm MCP: AMD ROCm Tooling & Documentation

Provides LLMs with direct tools for compiling HIP kernels, querying HIP/ROCm API documentation, and inspecting system topology via Model Context Protocol (MCP).

## Components

1. **`hip-compiler-mcp`**:
   - Compiles HIP C/C++ code into binary executables or object files targeting specific GPU architectures (e.g. `gfx1201`).
   - Supports passing compiler flags (e.g. `-O3`, `--offload-arch=gfx1201`, `-gline-tables-only`).
2. **`hip-docs-mcp`**:
   - Provides access to HIP language runtime specifications, API reference manuals, and architecture programming guides.
3. **`rocminfo-mcp`**:
   - Queries system GPU topology, HSA agents, compute units, and memory pools without direct sysfs navigation.

## Usage with Claude

When configured in Claude settings (`claude_desktop_config.json` or `~/.claude/settings.json`), Claude can invoke these tools directly during kernel development and optimization workflows.

### Entrypoint Execution
```bash
${GPU_LAB_VENV}/bin/hip-compiler-mcp
${GPU_LAB_VENV}/bin/hip-docs-mcp
${GPU_LAB_VENV}/bin/rocminfo-mcp
```
