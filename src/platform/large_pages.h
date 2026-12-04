// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <cstddef>

#include "util/result.h"

// Large-page (huge-page) aligned allocation for the transposition table.
//
// This header and large_pages.cpp belong to the search library (compiled with the AVX2 flags),
// NOT to minimice_platform, which holds only the baseline-ISA startup code.
//
// Linux:   mmap(MAP_ANONYMOUS). With require_large_pages the mapping uses MAP_HUGETLB (explicit
//          huge pages from the reserved pool) and a failure is an error. Without it, the
//          mapping is 2 MiB aligned and madvise(MADV_HUGEPAGE) is applied as a best-effort
//          hint (transparent huge pages); the hint failing is not an error because large pages
//          were not requested.
// Windows: VirtualAlloc. With require_large_pages the call enables SeLockMemoryPrivilege for
//          the process token and allocates with MEM_LARGE_PAGES; a missing privilege or
//          exhausted large-page memory is an error whose text names the cause. Without it, a
//          plain MEM_RESERVE | MEM_COMMIT allocation is made.
// Both return zero-filled, page-aligned memory (alignment is at least 4096 bytes, so at least
// one cache line). Thread-safe; no global state besides the one-time privilege adjustment.
namespace mm::platform {

// Allocates `bytes` (> 0). With require_large_pages the size is rounded up internally to a
// multiple of the large page size (Windows: GetLargePageMinimum(); Linux: the default huge page
// size, the Hugepagesize line of /proc/meminfo); large_free must still be given the ORIGINAL
// `bytes` so it can round identically. Returns an error (never a silent fallback to small
// pages) when large pages were required and are not available; also returns an error on
// out-of-memory.
[[nodiscard]] Result<void*> aligned_large_alloc(std::size_t bytes, bool require_large_pages);

// Releases a block from aligned_large_alloc. `bytes` and `require_large_pages` must equal the
// values given to the allocation call. Passing a null pointer is a no-op.
void large_free(void* ptr, std::size_t bytes, bool require_large_pages) noexcept;

}  // namespace mm::platform
