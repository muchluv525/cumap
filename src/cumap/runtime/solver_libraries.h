// SPDX-License-Identifier: BSD-3-Clause
#pragma once

namespace cumap {
// Only needed by the MSVC CLI with delayed CUDA math imports. Reports load
// failures through the same exception boundary as native cuNLS failures.
void EnsureSolverLibraries();
}  // namespace cumap
