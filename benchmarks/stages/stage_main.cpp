#include "stage_timing.hpp"

#include "benchmark.hpp"
#include "scoring/candidate_scoring.hpp"
#include "vectorforge/filtered_count.hpp"
#include "vectorforge/scalar_reference.hpp"
#include "vectorforge/validated_dataset.hpp"

#include <algorithm>
#include <bit>
#include <cfenv>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <system_error>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace {
using namespace vectorforge;
using namespace vectorforge::benchmark;

constexpr std::size_t warmups = 2, iterations = 12;
constexpr std::uint64_t seed = 0x56463112CULL;
constexpr std::int64_t cutoff = 1'700'000'000;
const std::array filters{Predicate{0, Comparison::equal, std::int32_t{7}},
                         Predicate{1, Comparison::equal, std::int32_t{2}},
                         Predicate{2, Comparison::greater_equal, cutoff}};
const std::array workloads{Workload{"N100K-S1", 100'000, 128, 1, 20, 1024},
                           Workload{"N100K-S90", 100'000, 128, 90, 20, 1024},
                           Workload{"N10K-S1", 10'000, 128, 1, 20, 1024}};

void require(bool condition, const char* diagnostic) {
    if (!condition) { throw std::runtime_error(diagnostic); }
}

struct Environment {
    std::fenv_t previous{};
    int previous_errno = errno;

    Environment() { require(std::fegetenv(&previous) == 0, "cannot save FP environment"); }
    ~Environment() { (void)std::fesetenv(&previous); errno = previous_errno; }
    Environment(const Environment&) = delete;
    Environment& operator=(const Environment&) = delete;
};

unsigned mxcsr() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    return _mm_getcsr();
#else
    return 0;
#endif
}

void prepare() {
    require(std::fesetenv(FE_DFL_ENV) == 0 && std::fegetround() == FE_TONEAREST &&
            std::fetestexcept(FE_ALL_EXCEPT) == 0, "unsupported benchmark FP environment");
#if defined(__x86_64__) || defined(_M_X64)
    require((mxcsr() & 0xffc0U) == 0x1f80U, "benchmark requires masked MXCSR and FTZ/DAZ off");
#endif
    errno = 0;
}

enum class Mode { production, disabled, timed };
constexpr std::array modes{Mode::production, Mode::disabled, Mode::timed};
constexpr std::array mode_names{"T0", "T1", "T2"};

std::vector<ScoredRecord> invoke(Mode mode, const ValidatedDataset& snapshot, std::span<const float> query,
                                 std::span<const Predicate> predicates, std::size_t k, std::size_t batch,
                                 StageTrace& trace) {
    if (mode == Mode::production) { return execute_batched(snapshot, query, predicates, k, batch); }
    return execute_batched_stages(snapshot, query, predicates, k, batch, mode == Mode::timed ? &trace : nullptr);
}

void exact(std::span<const ScoredRecord> actual, std::span<const ScoredRecord> expected) {
    require(actual.size() == expected.size(), "reference result count mismatch");
    for (std::size_t index = 0; index < actual.size(); ++index) {
        require(actual[index].id == expected[index].id && std::bit_cast<std::uint32_t>(actual[index].score) ==
                std::bit_cast<std::uint32_t>(expected[index].score), "reference result ID/order/score bits mismatch");
    }
}

std::uint64_t fingerprint(std::span<const ScoredRecord> records) {
    std::uint64_t hash = 14'695'981'039'346'656'037ULL;
    for (const auto& record : records) {
        hash = (hash ^ record.id) * 1'099'511'628'211ULL;
        hash = (hash ^ std::bit_cast<std::uint32_t>(record.score)) * 1'099'511'628'211ULL;
    }
    return hash;
}

struct Counts {
    std::size_t predicate_evaluations = 0;
    std::size_t windows = 0;
};

ColumnBatch make_columns(std::span<const std::int32_t> flags, std::size_t batch_size, Counts& counts) {
    std::vector<std::int32_t> tenant(flags.size(), 7), category(flags.size(), 2);
    std::vector<std::int64_t> updated(flags.size(), cutoff + 1);
    std::size_t failed = 0, in_batch = 0;
    constexpr auto window = detail::candidate_window_capacity;
    for (std::size_t row = 0; row < flags.size(); ++row) {
        if (flags[row] != 0) {
            counts.predicate_evaluations += filters.size();
            ++in_batch;
        } else {
            const auto failed_predicate = failed++ % filters.size();
            counts.predicate_evaluations += failed_predicate + 1;
            switch (failed_predicate) {
            case 0: tenant[row] = 9; break;
            case 1: category[row] = 3; break;
            case 2: updated[row] = cutoff - 1; break;
            }
        }
        if ((row + 1) % batch_size == 0 || row + 1 == flags.size()) {
            counts.windows += (in_batch + window - 1) / window;
            in_batch = 0;
        }
    }
    std::vector<ColumnBatch::Column> columns;
    columns.emplace_back(std::move(tenant));
    columns.emplace_back(std::move(category));
    columns.emplace_back(std::move(updated));
    return ColumnBatch(std::move(columns));
}

struct Sample {
    Tick total = 0;
    Tick classified = 0;
    Mode mode = Mode::production;
    StageTrace trace;
};

Sample measure(const Workload& workload, const ValidatedDataset& snapshot, std::span<const float> query,
               std::span<const ScoredRecord> expected, Mode mode, const Counts& counts) {
    Sample sample;
    sample.mode = mode;
    prepare();
    const auto start = stage_clock();
    const auto result = invoke(mode, snapshot, query, filters, workload.k, workload.batch_size, sample.trace);
    sample.total = stage_clock() - start;

    exact(result, expected);
    for (const auto duration : sample.trace.elapsed) { require(duration >= 0, "negative stage duration"); }
    sample.classified = std::accumulate(sample.trace.elapsed.begin(), sample.trace.elapsed.end(), Tick{0});
    require(sample.total > 0 && sample.classified <= sample.total, "inconsistent outer time and stage sum");
    if (mode == Mode::timed) {
        require(sample.trace.regions == std::array<std::size_t, stage_count>{
                    1, counts.windows + 1, counts.windows, counts.windows, 1}, "unexpected stage or window count");
    } else {
        require(sample.classified == 0 && sample.trace.regions == std::array<std::size_t, stage_count>{},
                "unexpected instrumentation in a control mode");
    }
    return sample;
}

// The inner elapsed time is the adjacent-clock gap. The outer interval gives
// the cost of this standalone two-read loop. The compiler can fold trace
// updates unused by calibration. Neither figure is subtracted from queries.
std::pair<Tick, double> calibrate() {
    std::array<Tick, 4096> gaps{};
    prepare();
    const auto start = stage_clock();
    for (auto& gap : gaps) {
        StageTrace trace;
        trace.start();
        trace.transition(Stage::done);
        gap = trace.elapsed[0];
    }
    const auto elapsed = stage_clock() - start;
    std::ranges::sort(gaps);
    return {gaps[gaps.size() / 2], static_cast<double>(elapsed) / static_cast<double>(gaps.size())};
}

void csv_field(std::string_view value) {
    std::cout << ",\"";
    for (const auto c : value) {
        if (c == '"') { std::cout << '"'; }
        std::cout << c;
    }
    std::cout << '"';
}

void run(const Workload& workload, bool confirmation) {
    const auto info = metadata();
    require_performance_build(info, false);
    const Environment environment;
    prepare();
    Counts counts;
    std::vector<float> query;
    std::uint64_t dataset_hash = 0;
    std::size_t matches = 0;
    const auto snapshot = [&] {
        const auto source = make_dataset(workload, seed);
        dataset_hash = source.checksum;
        matches = source.qualifying;
        query = source.query;
        const auto columns = make_columns(source.columns.column<std::int32_t>(0), workload.batch_size, counts);
        return ValidatedDataset(columns, source.embeddings, source.ids);
    }();
    require(count_where(snapshot, filters, workload.batch_size) == matches, "real predicate match count differs from fixture");
    const auto expected = execute_scalar_reference(snapshot, query, filters, workload.k);
    require(expected.size() == workload.k, "unexpected oracle result count");
    const auto hash = fingerprint(expected);
    const auto [clock_gap, trace_pair] = calibrate();

    // One balanced cycle of all six permutations, repeated twice. The confirmation
    // process traverses the cycle in reverse, with each round's order reversed.
    constexpr std::array<std::array<std::size_t, 3>, 6> order{{
        {0, 1, 2}, {2, 1, 0}, {1, 2, 0}, {0, 2, 1}, {2, 0, 1}, {1, 0, 2}}};
    std::array<std::array<Sample, 3>, iterations> samples;
    for (std::size_t round = 0; round < warmups + iterations; ++round) {
        const auto ordinal = round < warmups ? round : round - warmups;
        const auto phase = ordinal % order.size();
        const auto& permutation = order[confirmation ? order.size() - 1 - phase : phase];
        for (std::size_t position = 0; position < modes.size(); ++position) {
            const auto mode = modes[permutation[confirmation ? modes.size() - 1 - position : position]];
            auto sample = measure(workload, snapshot, query, expected, mode, counts);
            if (round >= warmups) { samples[ordinal][position] = sample; }
        }
    }

    std::cout << "cell,run,round,position,mode,total_ns,validation_ns,filtering_ns,scoring_ns,heap_ns,sorting_ns,"
                 "classified_ns,residual_ns,regions,timer_calls,observed_windows,n,d,k,batch,window,matches,"
                 "predicate_evaluations_derived,expected_windows,seed,fixture_fingerprint,result_fingerprint,"
                 "warmups,iterations,clock_gap_ns,trace_pair_ns,matcher,provider,clock,fp,compiler,build,flags,cpu,os,environment,utc\n";
    for (std::size_t round = 0; round < samples.size(); ++round) {
        for (std::size_t position = 0; position < modes.size(); ++position) {
            const auto& sample = samples[round][position];
            const bool timed = sample.mode == Mode::timed;
            const auto regions = std::accumulate(sample.trace.regions.begin(), sample.trace.regions.end(), std::size_t{0});
            std::cout << workload.id << ',' << (confirmation ? "confirmation" : "primary") << ',' << round << ','
                      << position << ',' << mode_names[static_cast<std::size_t>(sample.mode)] << ',' << sample.total;
            for (const auto duration : sample.trace.elapsed) {
                std::cout << ',';
                if (timed) { std::cout << duration; }
            }
            if (timed) {
                std::cout << ',' << sample.classified << ',' << sample.total - sample.classified << ',' << regions
                          << ',' << regions + 1 << ',' << sample.trace.regions[static_cast<std::size_t>(Stage::scoring)];
            } else {
                std::cout << ",,,,,";
            }
            std::cout << ',' << workload.rows << ',' << workload.dimension << ',' << workload.k << ',' << workload.batch_size
                      << ',' << detail::candidate_window_capacity << ',' << matches << ',' << counts.predicate_evaluations
                      << ',' << counts.windows << ',' << seed << ',' << dataset_hash << ',' << hash << ',' << warmups << ','
                      << iterations << ',' << clock_gap << ',' << trace_pair
                      << ",prepared,scalar_std_fma,steady_clock,FE_DFL_ENV_NEAREST_clear_errno0";
            for (const auto* field : {&info.compiler, &info.build_type, &info.optimization_flags, &info.cpu,
                                      &info.os, &info.environment, &info.timestamp_utc}) {
                csv_field(*field);
            }
            std::cout << '\n';
        }
    }
}

struct Outcome {
    std::vector<ScoredRecord> result;
    std::string message;
    std::errc failure{};
    int error = 0, flags = 0, rounding = 0;
    unsigned csr = 0;
};

Outcome observe(Mode mode, const ValidatedDataset& snapshot, std::span<const float> query,
                std::span<const Predicate> predicates, std::size_t k, std::size_t batch, int rounding) {
    Outcome outcome;
    StageTrace trace;
    prepare();
    require(std::fesetround(rounding) == 0 && std::feraiseexcept(FE_DIVBYZERO) == 0, "cannot establish test FP state");
    errno = E2BIG;
    const auto capture = [&] {
        outcome.error = errno;
        outcome.csr = mxcsr();
        outcome.flags = std::fetestexcept(FE_ALL_EXCEPT);
        outcome.rounding = std::fegetround();
    };
    try {
        outcome.result = invoke(mode, snapshot, query, predicates, k, batch, trace);
        capture();
    } catch (const std::out_of_range& error) {
        capture(); outcome.failure = std::errc::result_out_of_range; outcome.message = error.what();
    } catch (const std::invalid_argument& error) {
        capture(); outcome.failure = std::errc::invalid_argument; outcome.message = error.what();
    } catch (const std::overflow_error& error) {
        capture(); outcome.failure = std::errc::value_too_large; outcome.message = error.what();
    }
    return outcome;
}

int check(bool expect_provider) {
    const Environment environment;
    const ColumnBatch columns({std::vector<std::int32_t>(9, 1)});
    const std::array<RecordID, 9> ids{9, 8, 7, 6, 5, 4, 3, 2, 1};
    const auto tiny = std::numeric_limits<float>::denorm_min();
    const EmbeddingBuffer underflow(9, 1, {tiny, -tiny, tiny, -tiny, tiny, -tiny, tiny, -tiny, tiny});
    const EmbeddingBuffer overflowing(9, 1, {0, std::numeric_limits<float>::max(), 1, 1, 1, 1, 1, 1, 1});
    const ValidatedDataset normal(columns, underflow, ids), bad_scores(columns, overflowing, ids);
    const std::array small{0.25F}, twice{2.0F};
    const std::array bad_index{Predicate{1, Comparison::equal, std::int32_t{1}}},
                     no_match{Predicate{0, Comparison::equal, std::int32_t{0}}};
    const auto compare = [&](const ValidatedDataset& data, std::span<const float> query,
                             std::span<const Predicate> predicates, std::size_t k, std::size_t batch,
                             std::errc failure = {}, int rounding = FE_TONEAREST) {
        const auto reference = observe(Mode::production, data, query, predicates, k, batch, rounding);
        require(reference.failure == failure, "unexpected baseline failure classification");
        for (const auto mode : {Mode::disabled, Mode::timed}) {
            const auto actual = observe(mode, data, query, predicates, k, batch, rounding);
            exact(actual.result, reference.result);
            require(actual.failure == reference.failure && actual.message == reference.message &&
                    actual.error == reference.error && actual.flags == reference.flags && actual.csr == reference.csr &&
                    actual.rounding == reference.rounding, "stage observer changed exception/errno/FP state");
        }
        return reference;
    };

    const std::array all{Predicate{0, Comparison::equal, std::int32_t{1}}};
    const auto signed_zeros = compare(normal, small, {}, 9, 4);
    const auto prepared_zeros = compare(normal, small, all, 9, 4);
    exact(prepared_zeros.result, signed_zeros.result);
    require(signed_zeros.result.size() == ids.size() && signed_zeros.result[0].id == 1 && signed_zeros.result[1].id == 2 &&
            std::bit_cast<std::uint32_t>(signed_zeros.result[0].score) == 0 &&
            std::bit_cast<std::uint32_t>(signed_zeros.result[1].score) == 0x8000'0000U, "signed-zero fixture changed");
    compare(normal, small, {}, 5, 4, {}, FE_DOWNWARD);
    compare(bad_scores, twice, {}, 1, 4, std::errc::value_too_large);
    compare(bad_scores, twice, all, 1, 4, std::errc::value_too_large);
    compare(bad_scores, twice, {}, 0, 4);
    compare(bad_scores, twice, no_match, 1, 4);
    compare(normal, small, bad_index, 0, 4, std::errc::result_out_of_range);
    compare(normal, {}, bad_index, 0, 4, std::errc::invalid_argument);
    const auto zero_batch = compare(normal, {}, bad_index, 0, 0, std::errc::invalid_argument);
    require(zero_batch.message == "batch size must be positive", "batch size must be validated first");
    if (expect_provider && (signed_zeros.error != ERANGE || prepared_zeros.error != ERANGE)) {
        std::cout << "SKIP: no interposed fmaf range effect observed\n";
        return 77;
    }
    std::cout << "PASS: stages preserve tested query results, diagnostics and FP/errno effects; provider check="
              << expect_provider << '\n';
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--check") { return check(false); }
        if (argc == 2 && std::string_view(argv[1]) == "--check-provider") { return check(true); }
        const bool confirmation = argc == 3 && std::string_view(argv[2]) == "--confirm";
        require(argc == 2 || confirmation, "usage: vectorforge_stage_study CELL [--confirm] | --check");
        const auto workload = std::ranges::find(workloads, std::string_view(argv[1]), &Workload::id);
        require(workload != workloads.end(), "expected one of N100K-S1, N100K-S90, N10K-S1");
        run(*workload, confirmation);
    } catch (const std::exception& error) {
        std::cerr << "stage study: " << error.what() << '\n';
        return 1;
    }
}
