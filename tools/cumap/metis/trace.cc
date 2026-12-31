#include <cstdio>
#include <cstring>

#include <windows.h>
extern "C" {
#include <metis.h>
}
static LONG trap(EXCEPTION_POINTERS* ep) {
  auto r = ep->ExceptionRecord;
  MEMORY_BASIC_INFORMATION mb = {};
  VirtualQuery(r->ExceptionAddress, &mb, sizeof mb);
  char file[MAX_PATH] = "";
  GetModuleFileNameA((HMODULE)mb.AllocationBase, file, sizeof file);
  printf("SEH %08lX pc=%p %s + 0x%llX op=%llu mem=0x%llX\n",
         r->ExceptionCode,
         r->ExceptionAddress,
         file,
         (unsigned long long)r->ExceptionAddress -
             (unsigned long long)mb.AllocationBase,
         (unsigned long long)r->ExceptionInformation[0],
         (unsigned long long)r->ExceptionInformation[1]);
  CONTEXT ctx = *ep->ContextRecord;
  VirtualQuery((void*)r->ExceptionInformation[1], &mb, sizeof mb);
  GetModuleFileNameA((HMODULE)mb.AllocationBase, file, sizeof file);
  printf("target module=%s +0x%llX protect=0x%lX\n",
         file,
         r->ExceptionInformation[1] - (unsigned long long)mb.AllocationBase,
         mb.Protect);
  for (int i = 0; i < 12 && ctx.Rip; i++) {
    DWORD64 base = 0;
    RUNTIME_FUNCTION* fr = RtlLookupFunctionEntry(ctx.Rip, &base, NULL);
    VirtualQuery((void*)ctx.Rip, &mb, sizeof mb);
    GetModuleFileNameA((HMODULE)mb.AllocationBase, file, sizeof file);
    printf("  %s +0x%llX\n",
           file,
           ctx.Rip - (unsigned long long)mb.AllocationBase);
    if (!fr) {
      ctx.Rip = *(DWORD64*)ctx.Rsp;
      ctx.Rsp += 8;
      continue;
    }
    void* handler = nullptr;
    DWORD64 est = 0;
    RtlVirtualUnwind(
        UNW_FLAG_NHANDLER, base, ctx.Rip, fr, &ctx, &handler, &est, nullptr);
  }
  return EXCEPTION_EXECUTE_HANDLER;
}
int main(int argc, char** argv) {
  char file[MAX_PATH];
  GetModuleFileNameA(GetModuleHandleA("metis.dll"), file, sizeof file);
  printf("loaded=%s idx=%zu real=%zu noptions=%d header=%d.%d.%d\n",
         file,
         sizeof(idx_t),
         sizeof(real_t),
         METIS_NOPTIONS,
         METIS_VER_MAJOR,
         METIS_VER_MINOR,
         METIS_VER_SUBMINOR);
  idx_t opts[128] = {};
  memset(opts, 0x5c, sizeof opts);
  int r = METIS_SetDefaultOptions(opts);
  int bytes = 0;
  while (bytes < sizeof(opts) && ((unsigned char*)opts)[bytes] != 0x5c) ++bytes;
  printf("setdefaults code=%d bytes=%d expected=%zu\n",
         r,
         bytes,
         sizeof(idx_t) * METIS_NOPTIONS);
  idx_t nvtxs = 6, ncon = 1, xadj[] = {0, 2, 4, 7, 10, 12, 14},
        adjncy[] = {1, 2, 0, 2, 0, 1, 3, 2, 4, 5, 3, 5, 3, 4},
        w[] = {4, 4, 4, 4, 4, 4, 1, 1, 4, 4, 4, 4, 4, 4}, nparts = 2, ec = -1,
        part[6] = {};
  idx_t vwgt[] = {1, 1, 1, 1, 1, 1}, vsize[] = {1, 1, 1, 1, 1, 1};
  real_t tp[] = {.5, .5}, ub[] = {1.03};
  int flags = argc > 1 ? atoi(argv[1]) : 0;
  __try {
    r = METIS_PartGraphKway(&nvtxs,
                            &ncon,
                            xadj,
                            adjncy,
                            (flags & 1) ? vwgt : nullptr,
                            (flags & 2) ? vsize : nullptr,
                            (flags & 4) ? nullptr : w,
                            &nparts,
                            (flags & 8) ? tp : nullptr,
                            (flags & 16) ? ub : nullptr,
                            (flags & 32) ? nullptr : opts,
                            &ec,
                            part);
    printf("flags=%d rc=%d cut=%d parts:", flags, r, ec);
    for (int i = 0; i < 6; i++) printf(" %d", part[i]);
    puts("");
    return 0;
  } __except (trap(GetExceptionInformation())) {
    return 3;
  }
}
