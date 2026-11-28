#pragma once

#include <atomic>
#include <cstddef>

namespace vectorforge::consumer::detail {

// The request count also serves as the end sentinel. The caller starts at a
// valid index and uses a positive stride.
inline std::size_t next_cyclic_index(std::size_t index, std::size_t stride, std::size_t count) noexcept {
    return stride < count - index ? index + stride : count;
}

inline std::size_t claim_query(std::atomic<std::size_t>& next, std::size_t count) noexcept {
    auto index = next.load(std::memory_order_relaxed);
    // The successful CAS reserves exactly one index. Once next reaches count,
    // exhausted workers leave it there, even when count is SIZE_MAX.
    while (index < count) {
        if (next.compare_exchange_weak(index, index + 1, std::memory_order_relaxed)) { return index; }
    }
    return count;
}

} // namespace vectorforge::consumer::detail
