#pragma once

#include "vectorforge/batched_executor.hpp"

#include <array>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>

namespace vectorforge::benchmark {

using Tick = std::int64_t;

inline Tick stage_clock() noexcept {
    const auto saved_errno = errno;
    const auto tick = std::chrono::steady_clock::now();
    errno = saved_errno;
    return std::chrono::duration_cast<std::chrono::nanoseconds>(tick.time_since_epoch()).count();
}

enum class Stage : std::size_t { validation, filtering, scoring, heap, sorting, done };
inline constexpr auto stage_count = static_cast<std::size_t>(Stage::done);

// One trace per synchronous query. Each adjacent pair of timestamps is charged
// to exactly one stage. No storage allocation or FP arithmetic in the observer.
struct StageTrace {
    std::array<Tick, stage_count> elapsed{};
    std::array<std::size_t, stage_count> regions{};

    void start() noexcept { last_ = stage_clock(); }

    void transition(Stage next) noexcept {
        const auto now = stage_clock();
        const auto index = static_cast<std::size_t>(active_);
        elapsed[index] += now - last_;
        ++regions[index];
        last_ = now;
        active_ = next;
    }

private:
    Tick last_ = 0;
    Stage active_ = Stage::validation;
};

// Defined only in the opt-in benchmark executor object. Null trace is T1.
std::vector<ScoredRecord> execute_batched_stages(
    const ValidatedDataset& dataset, std::span<const float> query,
    std::span<const Predicate> predicates, std::size_t k, std::size_t batch_size, StageTrace* trace);

} // namespace vectorforge::benchmark
