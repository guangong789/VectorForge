#include "query_batch.hpp"
#include "query_batch_scheduling.hpp"

#include <vectorforge/batched_executor.hpp>
#include <vectorforge/column_batch.hpp>
#include <vectorforge/embedding_buffer.hpp>
#include <vectorforge/scalar_reference.hpp>
#include <vectorforge/validated_dataset.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cfenv>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <iostream>
#include <limits>
#include <mutex>
#include <new>
#include <source_location>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <type_traits>
#include <typeinfo>
#include <utility>

namespace {
using namespace vectorforge;
using namespace vectorforge::consumer;
using namespace std::chrono_literals;

constexpr std::array policies{SchedulingPolicy::contiguous, SchedulingPolicy::round_robin, SchedulingPolicy::dynamic};

static_assert(std::is_copy_constructible_v<QueryBatch>);
static_assert(std::is_nothrow_move_constructible_v<QueryBatch>);
static_assert(!std::is_copy_assignable_v<QueryBatch>);
static_assert(!std::is_move_assignable_v<QueryBatch>);

void check(bool condition, const char* message,
           const std::source_location location = std::source_location::current()) {
    if (!condition) { throw std::runtime_error(std::to_string(location.line()) + " " + message); }
}

template <class Error, class Function>
void expect_throw(Function&& function, const char* message) {
    try { std::forward<Function>(function)(); }
    catch (const Error& error) { check(typeid(error) == typeid(Error), message); return; }
    throw std::runtime_error(message);
}

class TestEvent {
public:
    void signal() {
        {
            const std::lock_guard lock(mutex_);
            signaled_ = true;
        }
        ready_.notify_all();
    }

    bool wait_for(std::chrono::milliseconds timeout = 2s) {
        std::unique_lock lock(mutex_);
        return ready_.wait_for(lock, timeout, [&] { return signaled_; });
    }

private:
    std::mutex mutex_;
    std::condition_variable ready_;
    bool signaled_ = false;
};

struct InjectedSetupFailure {};

void exact(std::span<const ScoredRecord> actual, std::span<const ScoredRecord> expected) {
    check(actual.size() == expected.size(), "record count");
    for (std::size_t i = 0; i < actual.size(); ++i) {
        check(actual[i].id == expected[i].id, "ID and ordering");
        check(std::bit_cast<std::uint32_t>(actual[i].score) == std::bit_cast<std::uint32_t>(expected[i].score), "FP32 bits");
    }
}

Predicate flag(std::int32_t value) { return {0, Comparison::equal, value}; }

std::shared_ptr<const ValidatedDataset> snapshot() {
    const ColumnBatch columns({std::vector<std::int32_t>{1, 1, 2, 4, 3, 2, 3},
                               std::vector<float>{1, 2, 0, 3, 1, 5, -1}});
    constexpr auto tiny = std::numeric_limits<float>::denorm_min();
    constexpr auto largest = std::numeric_limits<float>::max();
    const EmbeddingBuffer embeddings(7, 3, {1, 0, 0, 1, 0, 0, 16'777'216.0F, 1, -16'777'216.0F,
        tiny, -0.0F, 0, largest, 0, 0, 0, 1, 1, -2, 2, 5});
    const std::array<RecordID, 7> ids{90, 8, 23, 4, 51, 22, 1};
    return std::make_shared<const ValidatedDataset>(columns, embeddings, ids);
}

std::vector<QueryRequest> requests() {
    return {
        {{1, 0, 0}, {flag(1), {1, Comparison::greater_equal, 1.0F}}, 2, 3},
        {{1, 0, 0}, {}, 0, 5},
        {{1, 0, 0}, {flag(99)}, 9, 1},
        {{1, 0, 0}, {}, 9, std::numeric_limits<std::size_t>::max()},
        {{1, 1, 1}, {flag(2)}, 7, 2},
        {{2, 0, 0}, {flag(4)}, 1, 4},
        {{1, 0, 0}, {flag(3)}, 1, 1},
    };
}

const QueryRecords& records(const BatchResult& batch, std::size_t index) {
    const auto& slot = batch.queries.at(index);
    check(slot.started <= slot.finished, "query interval is ordered");
    if (const auto* error = std::get_if<std::exception_ptr>(&slot.outcome)) { std::rethrow_exception(*error); }
    return std::get<QueryRecords>(slot.outcome);
}

template <class Error>
void expect_query_error(const BatchResult& batch, std::size_t index) {
    const auto& error = std::get<std::exception_ptr>(batch.queries.at(index).outcome);
    check(error != nullptr, "captured exception");
    expect_throw<Error>([&] { std::rethrow_exception(error); }, "missing query exception");
}

void index_boundaries() {
    const auto limit = std::numeric_limits<std::size_t>::max();
    check(detail::next_cyclic_index(limit - 4, 3, limit) == limit - 1, "last cyclic index is in bounds");
    check(detail::next_cyclic_index(limit - 1, 3, limit) == limit, "cyclic advancement stops before overflow");
    check(detail::next_cyclic_index(0, limit, limit) == limit, "cyclic stride can equal request count");
    std::atomic<std::size_t> next{limit - 2};
    check(detail::claim_query(next, limit) == limit - 2, "first boundary claim");
    check(detail::claim_query(next, limit) == limit - 1, "last valid boundary claim");
    for (unsigned i = 0; i < 4; ++i) {
        check(detail::claim_query(next, limit) == limit && next.load() == limit, "exhausted claims never advance");
    }
    std::atomic<std::size_t> empty{0};
    check(detail::claim_query(empty, 0) == 0 && empty.load() == 0, "empty claims never advance");
}

void equivalent_batches(SchedulingPolicy policy) {
    const auto data = snapshot();
    auto input = requests();
    std::vector<QueryRecords> expected;
    for (const auto& request : input) {
        auto oracle = execute_scalar_reference(*data, request.query, request.predicates, request.k);
        exact(execute_batched(*data, request.query, request.predicates, request.k, request.batch_size), oracle);
        expected.push_back(std::move(oracle));
    }
    exact(expected[0], std::array{ScoredRecord{8, 1}, ScoredRecord{90, 1}});
    exact(expected[4], std::array{ScoredRecord{22, 2}, ScoredRecord{23, 0}});
    exact(expected[5], std::array{ScoredRecord{4, std::bit_cast<float>(std::uint32_t{2})}});

    const QueryBatch batch(data, input);
    input.clear(); // The batch owns its prepared inputs independently of the caller.
    const auto serial = batch.execute(std::nullopt, true, policy);
    check(serial.requested_workers == 1 && serial.effective_workers == 1 && serial.started_workers == 0 &&
          serial.observed_peak_queries == 1, "direct serial execution metrics");
    for (std::size_t i = 0; i < expected.size(); ++i) { exact(records(serial, i), expected[i]); }
    for (const auto budget : std::array<std::size_t, 6>{1, 2, 3, 4, 7, std::numeric_limits<std::size_t>::max()}) {
        using Visits = std::array<std::atomic<unsigned>, 7>;
        Visits visits{};
        const BatchTestHooks hooks{
            .context = &visits,
            .before_query = [](void* context, std::size_t index) {
                static_cast<Visits*>(context)->at(index).fetch_add(1, std::memory_order_relaxed);
            },
        };
        const auto active = batch.execute(budget, true, policy, hooks);
        const auto effective = std::min(budget, expected.size());
        check(active.queries.size() == expected.size(), "one slot per request");
        check(active.requested_workers == budget && active.effective_workers == effective &&
              active.started_workers == effective, "explicit worker metrics");
        check(active.observed_peak_queries >= 1 && active.observed_peak_queries <= effective, "observed peak is bounded");
        const auto& assignment = active.observed_worker_by_request;
        check(assignment.size() == expected.size(), "worker assignment recorded for every request");
        for (std::size_t i = 0; i < expected.size(); ++i) {
            check(visits.at(i).load() == 1, "each request ran exactly once");
            check(assignment[i] < effective, "request assigned to a started worker");
            if (policy == SchedulingPolicy::round_robin) { check(assignment[i] == i % effective, "cyclic ownership"); }
            exact(records(active, i), expected[i]);
        }
        if (policy == SchedulingPolicy::contiguous) {
            check(std::ranges::is_sorted(assignment), "contiguous ownership");
            for (std::size_t worker = 0; worker < effective; ++worker) {
                const auto width = expected.size() / effective + (worker < expected.size() % effective ? 1 : 0);
                check(static_cast<std::size_t>(std::ranges::count(assignment, worker)) == width, "contiguous partition width");
            }
        }
    }
    const auto unobserved = batch.execute(2, false, policy);
    check(!unobserved.observed_peak_queries && unobserved.observed_worker_by_request.empty(), "normal execution does not instrument concurrency");
    expect_throw<std::invalid_argument>([&] { (void)batch.execute(0, false, policy); }, "zero budget was accepted");
}

void empty_and_single(SchedulingPolicy policy) {
    const QueryBatch empty(snapshot(), {});
    for (const auto budget : {std::optional<std::size_t>{}, std::optional<std::size_t>{4}}) {
        const auto result = empty.execute(budget, true, policy);
        check(result.queries.empty() && result.effective_workers == 0 && result.started_workers == 0 &&
              result.observed_peak_queries == 0, "empty batch must not start workers");
    }
    expect_throw<std::invalid_argument>([&] { (void)empty.execute(0, false, policy); }, "zero budget accepted for an empty batch");
    expect_throw<std::invalid_argument>([] { (void)QueryBatch(nullptr, {}); }, "null snapshot accepted");

    const ColumnBatch columns({std::vector<std::int32_t>{}});
    const EmbeddingBuffer embeddings(0, 3, {});
    const auto data = std::make_shared<const ValidatedDataset>(columns, embeddings, std::span<const RecordID>{});
    const QueryBatch single(data, {{{1, 0, 0}, {flag(1)}, 1, 2}});
    const auto result = single.execute(4, true, policy);
    check(result.queries.size() == 1 && result.effective_workers == 1 && result.started_workers == 1 &&
          result.observed_peak_queries == 1, "one request with larger budget");
    check(records(result, 0).empty(), "query against an empty snapshot");
}

void ownership_and_moved_from(SchedulingPolicy policy) {
    const auto data = snapshot();
    const std::shared_ptr<const ValidatedDataset> alias(std::shared_ptr<const ValidatedDataset>{}, data.get());
    check(alias && alias.use_count() == 0, "fixture has a non-null pointer with no owner");
    expect_throw<std::invalid_argument>([&] { (void)QueryBatch(alias, {}); }, "non-owning snapshot alias accepted");

    QueryBatch source(data, {{{1, 0, 0}, {flag(1)}, 1, 3}});
    const QueryBatch copied(source);
    const QueryBatch moved(std::move(source));
    for (const auto* batch : {&copied, &moved}) {
        const auto result = batch->execute();
        exact(records(result, 0), std::array{ScoredRecord{8, 1}});
    }
    expect_throw<std::logic_error>([&] { (void)source.execute(); }, "moved-from batch was accepted");
    expect_throw<std::logic_error>([&] { (void)source.execute(0, false, policy); }, "snapshot check must precede budget validation");

    const ColumnBatch columns({std::vector<std::int32_t>{1}});
    const EmbeddingBuffer embeddings(1, 1, {1});
    const std::array<RecordID, 1> ids{42};
    const auto dataset = std::make_shared<ValidatedDataset>(columns, embeddings, ids);
    const ValidatedDataset new_owner(std::move(*dataset));
    const QueryBatch valid_handle(dataset, {{{1}, {}, 1, 1}});
    expect_throw<std::invalid_argument>([&] { (void)valid_handle.execute(0); }, "budget check must precede dataset access");
    expect_query_error<std::logic_error>(valid_handle.execute(1, false, policy), 0);
    check(QueryBatch(dataset, {}).execute().queries.empty(), "empty batch makes no dataset accesses");
    check(new_owner.record_ids().front() == ids.front(), "moved dataset remains owned separately");
}

void exception_isolation(SchedulingPolicy policy) {
    const QueryBatch batch(snapshot(), {
        {{1, 0}, {}, 0, 1},
        {{1, 0, 0}, {flag(1)}, 1, 3},
        {{2, 0, 0}, {flag(3)}, 1, 4},
        {{1, 0, 0}, {{99, Comparison::equal, std::int32_t{1}}}, 1, 1},
        {{1, 0, 0}, {flag(1)}, 1, 2},
        {{1, 0, 0}, {flag(4)}, 1, 1},
    });
    const BatchTestHooks hooks{.before_query = [](void*, std::size_t index) {
        if (index == 4) { throw std::bad_alloc{}; } // Consumer capture seam, not a global allocator override.
    }};
    for (const auto budget : {std::optional<std::size_t>{}, std::optional<std::size_t>{1}, std::optional<std::size_t>{2}}) {
        const auto result = batch.execute(budget, true, policy, hooks);
        expect_query_error<std::invalid_argument>(result, 0);
        exact(records(result, 1), std::array{ScoredRecord{8, 1}});
        expect_query_error<std::overflow_error>(result, 2);
        expect_query_error<std::out_of_range>(result, 3);
        expect_query_error<std::bad_alloc>(result, 4);
        exact(records(result, 5), std::array{ScoredRecord{4, std::numeric_limits<float>::denorm_min()}});
        check(*result.observed_peak_queries <= result.effective_workers, "failed queries leave the active count");
    }
}

void controlled_overlap_and_lifetime(SchedulingPolicy policy) {
    struct Run {
        std::weak_ptr<const ValidatedDataset> data;
        TestEvent first_active, last_finished;
        std::array<std::atomic<unsigned>, 2> visits{};
        std::array<std::size_t, 2> completion{};
        std::atomic<std::size_t> next{0};
    } run;
    BatchResult result{};
    {
        auto data = snapshot();
        run.data = data;
        const QueryBatch batch(std::move(data), {
            {{1, 0, 0}, {flag(1)}, 1, 3}, {{2, 0, 0}, {flag(4)}, 1, 2},
        });
        const BatchTestHooks hooks{
            .context = &run,
            .before_query = [](void* context, std::size_t index) {
                auto& state = *static_cast<Run*>(context);
                const auto visits = state.visits.at(index).fetch_add(1, std::memory_order_relaxed);
                if (visits != 0) { throw std::runtime_error("repeated request"); }
                if (index == 0) {
                    state.first_active.signal();
                    check(state.last_finished.wait_for(), "timed out waiting for request 1 to finish");
                }
                if (index == 1) { check(state.first_active.wait_for(), "timed out waiting for request 0 to enter"); }
                check(!state.data.expired(), "only the batch retains the snapshot");
            },
            .after_query = [](void* context, std::size_t index) {
                auto& state = *static_cast<Run*>(context);
                const auto order = state.next.fetch_add(1, std::memory_order_relaxed);
                if (order < state.completion.size()) { state.completion[order] = index; }
                if (index == 1) { state.last_finished.signal(); }
            },
        };
        result = batch.execute(2, true, policy, hooks);
        check(!run.data.expired(), "batch retained snapshot across join");
    }
    check(run.data.expired(), "returned result does not retain snapshot");
    exact(records(result, 0), std::array{ScoredRecord{8, 1}});
    exact(records(result, 1), std::array{ScoredRecord{4, std::bit_cast<float>(std::uint32_t{2})}});
    check(result.observed_peak_queries == 2, "two queries entered the instrumented interval together");
    check(run.next == 2 && run.completion == std::array<std::size_t, 2>{1, 0}, "controlled completion order");
    for (const auto& count : run.visits) { check(count == 1, "request ran exactly once"); }
}

void partial_start_failure(SchedulingPolicy policy) {
    struct Run {
        TestEvent entered, missing_launch;
        bool timed_out = false;
        bool first_finished = false;
    } run;
    const QueryBatch batch(snapshot(), {{{1, 0, 0}, {}, 1, 3}, {{1, 0, 0}, {}, 1, 1}});
    const BatchTestHooks hooks{
        .context = &run,
        .before_worker_start = [](void* context, std::size_t index) {
            if (index == 0) { return; }
            auto& state = *static_cast<Run*>(context);
            check(state.entered.wait_for(), "timed out waiting for first worker before launch injection");
            throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
        },
        .before_query = [](void* context, std::size_t index) {
            auto& state = *static_cast<Run*>(context);
            if (index != 0) { return; }
            state.entered.signal();
            state.timed_out = !state.missing_launch.wait_for(30ms);
        },
        .after_query = [](void* context, std::size_t index) noexcept {
            if (index == 0) { static_cast<Run*>(context)->first_finished = true; }
        },
    };
    expect_throw<std::system_error>([&] { (void)batch.execute(2, false, policy, hooks); }, "startup failure escaped as success");
    check(run.timed_out && run.first_finished, "missing second worker must time out and allow the first to join");
    check(batch.execute(2, false, policy).queries.size() == 2, "batch is reusable after infrastructure failure");
}

void missing_setup_participant(SchedulingPolicy policy) {
    struct Run {
        TestEvent first_query_entered;
        bool timed_out = false;
    } run;
    const QueryBatch batch(snapshot(), {{{1, 0, 0}, {}, 1, 3}, {{1, 0, 0}, {}, 1, 1}});
    const BatchTestHooks hooks{
        .context = &run,
        .after_environment_reset = [](void*, std::size_t index) {
            if (index == 0) { throw InjectedSetupFailure{}; }
        },
        .before_query = [](void* context, std::size_t index) {
            auto& state = *static_cast<Run*>(context);
            if (index == 0) { state.first_query_entered.signal(); return; }
            state.timed_out = !state.first_query_entered.wait_for(30ms);
        },
    };
    expect_throw<InjectedSetupFailure>([&] { (void)batch.execute(2, false, policy, hooks); }, "FP setup failure escaped as success");
    check(run.timed_out, "a setup failure must let the other worker time out and join");
}

void concurrent_calls_on_same_batch(SchedulingPolicy policy) {
    struct Invocation {
        TestEvent entered;
        TestEvent* peer = nullptr;
        std::optional<BatchResult> result;
        std::exception_ptr error;
    };
    const QueryBatch batch(snapshot(), requests());
    const auto expected = batch.execute();
    std::array<Invocation, 2> calls;
    calls[0].peer = &calls[1].entered;
    calls[1].peer = &calls[0].entered;
    const auto invoke = [&](std::size_t index, std::size_t budget) {
        auto& call = calls[index];
        const BatchTestHooks hooks{
            .context = &call,
            .before_query = [](void* context, std::size_t request) {
                if (request != 0) { return; }
                auto& state = *static_cast<Invocation*>(context);
                state.entered.signal();
                check(state.peer->wait_for(), "timed out waiting for the other execute invocation");
            },
        };
        try { call.result.emplace(batch.execute(budget, true, policy, hooks)); }
        catch (...) { call.error = std::current_exception(); }
    };
    std::jthread first(invoke, std::size_t{0}, std::size_t{1});
    std::jthread second(invoke, std::size_t{1}, std::size_t{2});
    first.join();
    second.join();
    for (std::size_t i = 0; i < calls.size(); ++i) {
        if (calls[i].error) { std::rethrow_exception(calls[i].error); }
        const auto& result = calls[i].result.value();
        check(result.requested_workers == i + 1 && result.started_workers == i + 1 &&
              result.observed_peak_queries >= 1 && result.observed_peak_queries <= i + 1,
              "each concurrent invocation has an independent budget and peak");
        check(result.queries.size() == expected.queries.size(), "concurrent call result size");
        for (std::size_t q = 0; q < result.queries.size(); ++q) { exact(records(result, q), records(expected, q)); }
    }
}

void floating_point_environment(SchedulingPolicy policy) {
    struct RestoreEnvironment {
        int saved_errno = errno;
        std::fenv_t saved;
        RestoreEnvironment() { check(std::fegetenv(&saved) == 0, "save test FP environment"); }
        ~RestoreEnvironment() { (void)std::fesetenv(&saved); errno = saved_errno; }
    } restore;
    const QueryBatch batch(snapshot(), {{{2, 0, 0}, {flag(4)}, 1, 3}, {{2, 0, 0}, {flag(4)}, 1, 1}});
    const BatchTestHooks hooks{
        .before_query = [](void*, std::size_t) {
            check(errno == 0, "query starts with zero errno");
            check(std::fegetround() == FE_TONEAREST && std::fetestexcept(FE_ALL_EXCEPT) == 0,
                  "query starts in clean nearest environment");
        },
        .after_query = [](void*, std::size_t) noexcept {
            (void)std::fesetround(FE_DOWNWARD);
            (void)std::feraiseexcept(FE_INEXACT);
            errno = ERANGE;
        },
    };
    check(std::fesetround(FE_UPWARD) == 0 && std::feraiseexcept(FE_DIVBYZERO) == 0, "seed caller FP state");
    const auto initial_flags = std::fetestexcept(FE_ALL_EXCEPT);
    for (const auto budget : {std::optional<std::size_t>{}, std::optional<std::size_t>{1}}) {
        errno = E2BIG;
        const auto result = batch.execute(budget, false, policy, hooks);
        check(errno == E2BIG && std::fegetround() == FE_UPWARD && std::fetestexcept(FE_ALL_EXCEPT) == initial_flags,
              "caller retains its FP controls, status and errno");
        for (std::size_t i = 0; i < 2; ++i) { exact(records(result, i), std::array{ScoredRecord{4, std::bit_cast<float>(std::uint32_t{2})}}); }
    }
    expect_throw<std::invalid_argument>([&] { (void)batch.execute(0); }, "invalid budget before FP guard");
    check(std::fegetround() == FE_UPWARD && std::fetestexcept(FE_ALL_EXCEPT) == initial_flags,
          "pre-guard rejection does not reset caller FP state");

    const BatchTestHooks fail_setup{
        .after_environment_reset = [](void*, std::size_t) {
            check(std::fegetround() == FE_TONEAREST && std::fetestexcept(FE_ALL_EXCEPT) == 0,
                  "injected setup failure follows installation of default FP state");
            check(std::fesetround(FE_DOWNWARD) == 0 && std::feraiseexcept(FE_INEXACT) == 0,
                  "dirty the environment before the injected failure");
            errno = ERANGE;
            throw InjectedSetupFailure{};
        },
    };
    for (const auto budget : {std::optional<std::size_t>{}, std::optional<std::size_t>{2}}) {
        errno = E2BIG;
        expect_throw<InjectedSetupFailure>([&] { (void)batch.execute(budget, false, policy, fail_setup); },
                                           "setup failure must escape the batch, not fill a query slot");
        check(errno == E2BIG && std::fegetround() == FE_UPWARD && std::fetestexcept(FE_ALL_EXCEPT) == initial_flags,
              "exceptional batch exit restores caller FP state and errno");
    }
}
} // namespace

int main() {
    try {
        index_boundaries();
        for (const auto policy : policies) {
            equivalent_batches(policy);
            empty_and_single(policy);
            ownership_and_moved_from(policy);
            exception_isolation(policy);
            controlled_overlap_and_lifetime(policy);
            partial_start_failure(policy);
            missing_setup_participant(policy);
            concurrent_calls_on_same_batch(policy);
            floating_point_environment(policy);
        }
        std::cout << "PASS all scheduling policies, index boundaries, bitwise equivalence, exception isolation and FP restoration\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Query batch test failed: " << error.what() << '\n';
        return 1;
    }
}
