#include "query_batch.hpp"
#include "query_batch_scheduling.hpp"

#include <vectorforge/batched_executor.hpp>
#include <vectorforge/validated_dataset.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cfenv>
#include <stdexcept>
#include <thread>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace vectorforge::consumer {
namespace {

class CallerEnvironment {
public:
    CallerEnvironment() : saved_errno_(errno) {
        if (std::fegetenv(&saved_) != 0) {
            errno = saved_errno_;
            throw std::runtime_error("cannot save caller floating-point environment");
        }
    }

    ~CallerEnvironment() noexcept {
        if (!restored_) { (void)restore(); }
    }

    [[nodiscard]] bool restore() noexcept {
        restored_ = std::fesetenv(&saved_) == 0;
        errno = saved_errno_;
        return restored_;
    }

    CallerEnvironment(const CallerEnvironment&) = delete;
    CallerEnvironment& operator=(const CallerEnvironment&) = delete;

private:
    int saved_errno_;
    std::fenv_t saved_;
    bool restored_ = false;
};

void reset_query_environment() {
    // Reset per request, including successive calls on the same worker.
    if (std::fesetenv(FE_DFL_ENV) != 0 || std::fegetround() != FE_TONEAREST ||
        std::fetestexcept(FE_ALL_EXCEPT) != 0) {
        throw std::runtime_error("unsupported default floating-point environment");
    }
#if defined(__x86_64__) || defined(_M_X64)
    constexpr unsigned mxcsr_control = 0xffc0U;
    constexpr unsigned masked_exceptions = 0x1f80U;
    // Require SSE exceptions masked, nearest rounding, and both FTZ and DAZ off.
    if ((_mm_getcsr() & mxcsr_control) != masked_exceptions) {
        throw std::runtime_error("unsupported default MXCSR controls");
    }
#endif
}

struct QueryActivity {
    std::atomic<std::size_t> active{0}, peak{0};
};

class ActiveQuery {
public:
    explicit ActiveQuery(QueryActivity* activity) noexcept : activity_(activity) {
        if (!activity_) { return; }
        const auto count = activity_->active.fetch_add(1, std::memory_order_relaxed) + 1;
        auto peak = activity_->peak.load(std::memory_order_relaxed);
        while (peak < count && !activity_->peak.compare_exchange_weak(peak, count, std::memory_order_relaxed)) {}
    }

    ~ActiveQuery() {
        if (activity_) { activity_->active.fetch_sub(1, std::memory_order_relaxed); }
    }

    ActiveQuery(const ActiveQuery&) = delete;
    ActiveQuery& operator=(const ActiveQuery&) = delete;

private:
    QueryActivity* activity_;
};

} // namespace

QueryBatch::QueryBatch(std::shared_ptr<const ValidatedDataset> snapshot, std::vector<QueryRequest> requests)
    : snapshot_(std::move(snapshot)), requests_(std::move(requests)) {
    if (!snapshot_ || snapshot_.use_count() == 0) {
        throw std::invalid_argument("query batch requires an owning snapshot handle");
    }
}

BatchResult QueryBatch::execute(std::optional<std::size_t> worker_budget, bool observe_concurrency, SchedulingPolicy policy
#ifdef VECTORFORGE_QUERY_BATCH_TESTING
                               , BatchTestHooks hooks
#endif
                               ) const {
    if (!snapshot_) { throw std::logic_error("cannot execute a moved-from query batch"); }
    const auto requested = worker_budget.value_or(1);
    if (requested == 0) { throw std::invalid_argument("worker budget must be positive"); }

    const auto count = requests_.size();
    const auto effective = std::min(requested, count);
    const auto initial_peak = observe_concurrency ? std::optional<std::size_t>{0} : std::nullopt;
    if (effective == 0) { return {{}, requested, 0, 0, initial_peak, {}}; }

    CallerEnvironment caller_environment;
    BatchResult result{std::vector<QueryResult>(count), requested, effective, 0, initial_peak, {}};
    if (observe_concurrency) { result.observed_worker_by_request.resize(count); }
    QueryActivity activity;
    const auto run_request = [&](std::size_t index, std::size_t worker) {
        const auto& request = requests_[index];
        auto& slot = result.queries[index];
        if (observe_concurrency) { result.observed_worker_by_request[index] = worker; }
        reset_query_environment(); // Failure here belongs to the batch infrastructure.
#ifdef VECTORFORGE_QUERY_BATCH_TESTING
        if (hooks.after_environment_reset) { hooks.after_environment_reset(hooks.context, index); }
#endif
        slot.started = QueryClock::now();
        {
            const ActiveQuery active(observe_concurrency ? &activity : nullptr);
            errno = 0;
            try {
#ifdef VECTORFORGE_QUERY_BATCH_TESTING
                if (hooks.before_query) { hooks.before_query(hooks.context, index); }
#endif
                slot.outcome.emplace<QueryRecords>(
                    execute_batched(*snapshot_, request.query, request.predicates, request.k, request.batch_size));
            } catch (...) {
                slot.outcome.emplace<std::exception_ptr>(std::current_exception());
            }
        }
        slot.finished = QueryClock::now();
#ifdef VECTORFORGE_QUERY_BATCH_TESTING
        if (hooks.after_query) { hooks.after_query(hooks.context, index); }
#endif
    };

    if (!worker_budget) {
        for (std::size_t index = 0; index < count; ++index) { run_request(index, 0); }
    } else {
        // Declare every borrowed object before the jthreads. If a later launch
        // fails, unwinding joins earlier workers before destroying those objects.
        std::vector<std::exception_ptr> infrastructure_errors(effective);
        std::atomic<std::size_t> next{0};
        std::vector<std::jthread> workers;
        workers.reserve(effective);
        const auto width = count / effective;
        const auto remainder = count % effective;
        for (std::size_t worker = 0, begin = 0; worker < effective; ++worker) {
            const auto end = begin + width + (worker < remainder ? 1 : 0);
#ifdef VECTORFORGE_QUERY_BATCH_TESTING
            if (hooks.before_worker_start) { hooks.before_worker_start(hooks.context, worker); }
#endif
            workers.emplace_back([&, worker, begin, end] {
                try {
                    switch (policy) {
                    case SchedulingPolicy::contiguous:
                        for (auto index = begin; index < end; ++index) { run_request(index, worker); }
                        break;
                    case SchedulingPolicy::round_robin:
                        for (auto index = worker; index < count; index = detail::next_cyclic_index(index, effective, count)) {
                            run_request(index, worker);
                        }
                        break;
                    case SchedulingPolicy::dynamic:
                        // Claiming only allocates indices. Thread start publishes inputs;
                        // join publishes the independent result slots to the caller.
                        for (auto index = detail::claim_query(next, count); index < count; index = detail::claim_query(next, count)) {
                            run_request(index, worker);
                        }
                        break;
                    default:
                        throw std::invalid_argument("unknown worker scheduling policy");
                    }
                } catch (...) {
                    infrastructure_errors[worker] = std::current_exception();
                }
            });
            ++result.started_workers;
            begin = end;
        }
        for (auto& worker : workers) { worker.join(); }
        for (const auto& error : infrastructure_errors) {
            if (error) { std::rethrow_exception(error); }
        }
    }
    if (observe_concurrency) { result.observed_peak_queries = activity.peak.load(std::memory_order_relaxed); }
    if (!caller_environment.restore()) { throw std::runtime_error("cannot restore caller floating-point environment"); }
    return result;
}

} // namespace vectorforge::consumer
