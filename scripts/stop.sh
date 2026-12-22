#!/usr/bin/env bash
# SPDX-License-Identifier: MulanPSL-2.0
#
# 幂等清理：删构建标记，并收掉本技能的残留进程（rbnx 有时不给 start.sh 的 trap
# 机会）。只匹配本技能的模块名，不碰别的包。
set -uo pipefail
PKG="${RBNX_PACKAGE_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
rm -f "$PKG/rbnx-build/.rbnx-built"
pkill -TERM -f "python3 -u -m object_seek_skill.atlas_bridge" 2>/dev/null || true
exit 0
