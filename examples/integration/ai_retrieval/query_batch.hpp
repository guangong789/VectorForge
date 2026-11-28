#pragma once

#include <vectorforge/query_types.hpp>

#include <chrono>
#include <cstddef>
#include <exception>
#include <memory>
#include <optional>
#include <variant>
#include <vector>

namespace vectorforge {
class ValidatedDataset;

namespace consumer {

struct QueryRequest {
    std::vector<float> query;
    std::vector<Predicate> predicates;
    std::size_t k;
    std::size_t batch_size;
};

using QueryClock = std::chrono::steady_clock;
using QueryRecords = std::vector<ScoredRecord>;

enum class SchedulingPolicy { contiguous, round_robin, dynamic };

struct QueryResult {
    std::variant<std::monostate, QueryRecords, std::exception_ptr> outcome;
    QueryClock::time_point started, finished;
};

struct BatchResult {
    std::vector<QueryResult> queries;
    std::size_t requested_workers;
    std::size_t effective_workers;
    std::size_t started_workers;
    std::optional<std::size_t> observed_peak_queries;
    std::vector<std::size_t> observed_worker_by_request;
};

#ifdef VECTORFORGE_QUERY_BATCH_TESTING
struct BatchTestHooks {
    void* context = nullptr;
    void (*before_worker_start)(void*, std::size_t) = nullptr;
    void (*after_environment_reset)(void*, std::size_t) = nullptr;
    void (*before_query)(void*, std::size_t) = nullptr;
    void (*after_query)(void*, std::size_t) = nullptr;
};
#endif

class QueryBatch {
public:
    // The snapshot's ownership group must keep the pointed-to dataset alive.
    QueryBatch(std::shared_ptr<const ValidatedDataset> snapshot, std::vector<QueryRequest> requests);
    QueryBatch(const QueryBatch&) = default;
    QueryBatch(QueryBatch&&) noexcept = default;
    QueryBatch& operator=(const QueryBatch&) = delete;
    QueryBatch& operator=(QueryBatch&&) = delete;

    // Omit the budget to run directly on the calling thread. An explicit positive
    // budget selects worker threads for this call, with contiguous assignment by
    // default. Observation also records a worker index for each request. Keep the batch alive and its
    // inputs unmodified (including through retained aliases). Concurrent calls
    // on the same unchanged batch are allowed. A moved-from batch throws
    // logic_error before budget validation. Infrastructure errors follow join.
    [[nodiscard]] BatchResult execute(std::optional<std::size_t> worker_budget = std::nullopt,
                                      bool observe_concurrency = false,
                                      SchedulingPolicy policy = SchedulingPolicy::contiguous
#ifdef VECTORFORGE_QUERY_BATCH_TESTING
                                      , BatchTestHooks hooks = {}
#endif
                                      ) const;

private:
    std::shared_ptr<const ValidatedDataset> snapshot_;
    std::vector<QueryRequest> requests_;
};

} // namespace consumer
} // namespace vectorforge
