#!/usr/bin/env bash
# SPDX-License-Identifier: MulanPSL-2.0
#
# 从本包的 capabilities/*.v1.toml + capabilities/lib/ 生成 MCP/gRPC 类型。
# 产物：rbnx-build/codegen/proto_gen、rbnx-build/codegen/robonix_mcp_types。
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
PKG="${RBNX_PACKAGE_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$PKG"

mkdir -p rbnx-build
rbnx codegen -p "$PKG" --mcp --out-dir "$PKG/rbnx-build/codegen"
touch rbnx-build/.rbnx-built
echo "[object_seek/build] codegen 完成"
