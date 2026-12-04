// SPDX-License-Identifier: AGPL-3.0-or-later
#include "platform/large_pages.h"

#include <cstdint>
#include <limits>
#include <string>
#include <system_error>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>

#include <cerrno>
#include <cstdio>
#endif

namespace mm::platform {

namespace {

[[nodiscard]] bool round_up(std::size_t value, std::size_t multiple, std::size_t& out) noexcept {
    const std::size_t remainder = value % multiple;
    if (remainder == 0) {
        out = value;
        return true;
    }
    const std::size_t add = multiple - remainder;
    if (value > std::numeric_limits<std::size_t>::max() - add) return false;
    out = value + add;
    return true;
}

}  // namespace

#if defined(_WIN32)

namespace {

[[nodiscard]] std::string windows_error_text(DWORD code) {
    char* buffer = nullptr;
    const DWORD length = FormatMessageA(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        nullptr, code, 0, reinterpret_cast<LPSTR>(&buffer), 0, nullptr);
    std::string text = "error " + std::to_string(static_cast<unsigned long>(code));
    if (length != 0 && buffer != nullptr) {
        std::string message(buffer, length);
        while (!message.empty() && (message.back() == '\n' || message.back() == '\r' ||
                                    message.back() == ' ' || message.back() == '.')) {
            message.pop_back();
        }
        text += " (" + message + ")";
    }
    if (buffer != nullptr) LocalFree(buffer);
    return text;
}

// Enables SeLockMemoryPrivilege on the process token once. Returns an empty string on success,
// otherwise the reason.
[[nodiscard]] std::string enable_lock_memory_privilege() {
    HANDLE token = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &token)) {
        return "OpenProcessToken failed: " + windows_error_text(GetLastError());
    }
    TOKEN_PRIVILEGES privileges{};
    privileges.PrivilegeCount = 1;
    privileges.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
    if (!LookupPrivilegeValueW(nullptr, L"SeLockMemoryPrivilege", &privileges.Privileges[0].Luid)) {
        const DWORD code = GetLastError();
        CloseHandle(token);
        return "LookupPrivilegeValue failed: " + windows_error_text(code);
    }
    SetLastError(ERROR_SUCCESS);
    const BOOL adjusted = AdjustTokenPrivileges(token, FALSE, &privileges, 0, nullptr, nullptr);
    const DWORD code = GetLastError();
    CloseHandle(token);
    if (!adjusted) return "AdjustTokenPrivileges failed: " + windows_error_text(code);
    if (code == ERROR_NOT_ALL_ASSIGNED) {
        return "the account does not hold the 'Lock pages in memory' privilege "
               "(SeLockMemoryPrivilege); grant it in the local security policy and sign in again";
    }
    return {};
}

// Size in bytes of one large page, or 0 if large pages are unsupported.
[[nodiscard]] std::size_t large_page_size() noexcept {
    return static_cast<std::size_t>(GetLargePageMinimum());
}

}  // namespace

Result<void*> aligned_large_alloc(std::size_t bytes, bool require_large_pages) {
    if (bytes == 0) return Result<void*>::fail("allocation size is zero");

    if (!require_large_pages) {
        void* ptr = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (ptr == nullptr) {
            return Result<void*>::fail("VirtualAlloc failed: " + windows_error_text(GetLastError()));
        }
        return Result<void*>::ok(ptr);
    }

    const std::size_t page = large_page_size();
    if (page == 0) return Result<void*>::fail("large pages are not supported on this system");

    static const std::string privilege_error = enable_lock_memory_privilege();
    if (!privilege_error.empty()) {
        return Result<void*>::fail("large pages unavailable: " + privilege_error);
    }

    std::size_t rounded = 0;
    if (!round_up(bytes, page, rounded)) return Result<void*>::fail("allocation size overflows");
    void* ptr = VirtualAlloc(nullptr, rounded, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES,
                             PAGE_READWRITE);
    if (ptr == nullptr) {
        return Result<void*>::fail("large page allocation failed (not enough contiguous physical "
                                   "memory, or large pages are not permitted): " +
                                   windows_error_text(GetLastError()));
    }
    return Result<void*>::ok(ptr);
}

void large_free(void* ptr, std::size_t bytes, bool require_large_pages) noexcept {
    (void)bytes;
    (void)require_large_pages;
    if (ptr == nullptr) return;
    // MEM_RELEASE frees the whole reservation; the size must then be zero.
    VirtualFree(ptr, 0, MEM_RELEASE);
}

#else

namespace {

constexpr std::size_t kTransparentHugePage = std::size_t{2} << 20U;

[[nodiscard]] std::string errno_text(int code) {
    return std::system_category().message(code) + " (errno " + std::to_string(code) + ")";
}

// Default huge page size configured in the kernel, from the Hugepagesize line of /proc/meminfo.
[[nodiscard]] std::size_t read_default_huge_page_size() noexcept {
    std::FILE* file = std::fopen("/proc/meminfo", "r");
    if (file == nullptr) return 0;
    std::size_t result = 0;
    char line[256];
    while (std::fgets(line, sizeof line, file) != nullptr) {
        unsigned long long kib = 0;
        if (std::sscanf(line, "Hugepagesize: %llu kB", &kib) == 1) {
            result = static_cast<std::size_t>(kib) * 1024U;
            break;
        }
    }
    std::fclose(file);
    return result;
}

// Size in bytes of the default huge page, or 0 if huge pages are unsupported.
[[nodiscard]] std::size_t large_page_size() noexcept {
    static const std::size_t size = read_default_huge_page_size();
    return size;
}

// Size the request is rounded to: the huge page size for MAP_HUGETLB, 2 MiB otherwise.
[[nodiscard]] std::size_t rounding_unit(bool require_large_pages) noexcept {
    return require_large_pages ? large_page_size() : kTransparentHugePage;
}

}  // namespace

Result<void*> aligned_large_alloc(std::size_t bytes, bool require_large_pages) {
    if (bytes == 0) return Result<void*>::fail("allocation size is zero");

    if (require_large_pages) {
        const std::size_t page = large_page_size();
        if (page == 0) {
            return Result<void*>::fail("large pages are not supported on this system");
        }
        std::size_t rounded = 0;
        if (!round_up(bytes, page, rounded)) {
            return Result<void*>::fail("allocation size overflows");
        }
        void* ptr = mmap(nullptr, rounded, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
        if (ptr == MAP_FAILED) {
            return Result<void*>::fail(
                "large pages unavailable: mmap with MAP_HUGETLB failed: " + errno_text(errno) +
                "; reserve huge pages with vm.nr_hugepages");
        }
        return Result<void*>::ok(ptr);
    }

    std::size_t rounded = 0;
    if (!round_up(bytes, kTransparentHugePage, rounded) ||
        rounded > std::numeric_limits<std::size_t>::max() - kTransparentHugePage) {
        return Result<void*>::fail("allocation size overflows");
    }
    // Map one extra huge page so the block can be aligned to 2 MiB, then trim the excess.
    const std::size_t total = rounded + kTransparentHugePage;
    void* raw = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) {
        return Result<void*>::fail("mmap failed: " + errno_text(errno));
    }
    const auto raw_addr = reinterpret_cast<std::uintptr_t>(raw);
    const std::uintptr_t aligned_addr =
        (raw_addr + kTransparentHugePage - 1U) & ~(static_cast<std::uintptr_t>(kTransparentHugePage) - 1U);
    const std::size_t head = static_cast<std::size_t>(aligned_addr - raw_addr);
    const std::size_t tail = total - head - rounded;
    if (head != 0) munmap(raw, head);
    if (tail != 0) munmap(reinterpret_cast<void*>(aligned_addr + rounded), tail);
    void* ptr = reinterpret_cast<void*>(aligned_addr);
#if defined(MADV_HUGEPAGE)
    // Best-effort hint for transparent huge pages; large pages were not requested, so a
    // refusal is not an error.
    (void)madvise(ptr, rounded, MADV_HUGEPAGE);
#endif
    return Result<void*>::ok(ptr);
}

void large_free(void* ptr, std::size_t bytes, bool require_large_pages) noexcept {
    if (ptr == nullptr) return;
    std::size_t rounded = 0;
    if (!round_up(bytes, rounding_unit(require_large_pages), rounded)) return;
    munmap(ptr, rounded);
}

#endif

}  // namespace mm::platform
