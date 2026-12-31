// SPDX-License-Identifier: BSD-3-Clause
#include "colmap/exe/gui.h"
#include "colmap/util/logging.h"
#include "colmap/util/oiio_utils.h"

int main(int argc, char** argv) {
  colmap::InitializeGlog(argv);
  colmap::EnsureOpenImageIOInitialized();
  return colmap::RunGraphicalUserInterface(argc, argv);
}
