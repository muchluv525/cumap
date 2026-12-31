// SPDX-License-Identifier: BSD-3-Clause
#include "cumap/runtime/solver_libraries.h"

#ifdef CUMAP_DELAY_CUDA12
#include <windows.h>

#include <stdexcept>
#include <string>
#endif

namespace cumap {
void EnsureSolverLibraries() {
#ifdef CUMAP_DELAY_CUDA12
  // Initialize once, before cuNLS runs any work on the solver stream.
  // Cache failures too. Keep the successful handles until process shutdown,
  // including destruction of any CUDA objects held in static storage.
  static const std::string error = []() -> std::string {
    for (const char* lib :
         {"cublas64_12.dll", "cusparse64_12.dll", "cusolver64_11.dll"}) {
      if (!GetModuleHandleA(lib) && !LoadLibraryA(lib)) {
        const auto code = GetLastError();
        return "Unable to load " + std::string(lib) +
               " or a dependency. Windows error " + std::to_string(code);
      }
    }
    return {};
  }();
  if (!error.empty()) throw std::runtime_error(error);
#endif
}
}  // namespace cumap
