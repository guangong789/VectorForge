#include "legacy_executor.hpp"
#include "execution/prepared_predicates.hpp"
#include "benchmark.hpp"

#include "vectorforge/filtered_count.hpp"
#include "vectorforge/scalar_reference.hpp"
#include "vectorforge/validated_dataset.hpp"
#include "scoring/candidate_scoring.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cfenv>
#include <chrono>
#include <iostream>
#include <locale>
#include <stdexcept>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace {
using namespace vectorforge;
using namespace vectorforge::benchmark;
using Tick = std::int64_t;
using Clock = std::chrono::steady_clock;
constexpr std::size_t warmups = 2, iterations = 12;
constexpr std::uint64_t seed = 0x56463112CULL;
constexpr std::int64_t cutoff = 1'700'000'000;
const std::array workloads{Workload{"N100K-S1", 100'000, 128, 1, 20, 1024},
                           Workload{"N100K-S90", 100'000, 128, 90, 20, 1024},
                           Workload{"N10K-S1", 10'000, 128, 1, 20, 1024}};
const std::array mixed{Predicate{0, Comparison::equal, std::int32_t{7}},
                       Predicate{1, Comparison::equal, std::int32_t{2}},
                       Predicate{2, Comparison::greater_equal, cutoff}};
const std::array single{Predicate{3, Comparison::equal, std::int64_t{1}}};
const std::array late{Predicate{0, Comparison::greater_equal, std::int32_t{7}},
                      Predicate{1, Comparison::greater_equal, std::int32_t{2}}, single[0]};
constexpr std::array<TrustedQuery*, 2> paths{execute_batched, execute_legacy_predicates};
constexpr std::array mode_names{"production", "legacy"};

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

void prepare() {
    require(std::fesetenv(FE_DFL_ENV) == 0 && std::fegetround() == FE_TONEAREST &&
            std::fetestexcept(FE_ALL_EXCEPT) == 0, "unsupported benchmark FP environment");
#if defined(__x86_64__) || defined(_M_X64)
    require((_mm_getcsr() & 0xffc0U) == 0x1f80U, "benchmark requires masked MXCSR and FTZ/DAZ off");
#endif
    errno = 0;
}

ColumnBatch make_columns(std::span<const std::int32_t> mask) {
    std::vector<std::int32_t> tenant(mask.size(), 7), category(mask.size(), 2);
    std::vector<std::int64_t> updated(mask.size(), cutoff + 1), flag(mask.begin(), mask.end());
    std::size_t rejected = 0;
    for (std::size_t row = 0; row < mask.size(); ++row) {
        if (mask[row] != 0) { continue; }
        switch (rejected++ % mixed.size()) {
        case 0: tenant[row] = 9; break;
        case 1: category[row] = 3; break;
        case 2: updated[row] = cutoff - 1; break;
        }
    }
    std::vector<ColumnBatch::Column> columns;
    columns.emplace_back(std::move(tenant));
    columns.emplace_back(std::move(category));
    columns.emplace_back(std::move(updated));
    columns.emplace_back(std::move(flag));
    return ColumnBatch(std::move(columns));
}

void exact(std::span<const ScoredRecord> result, std::span<const ScoredRecord> reference) {
    require(result.size() == reference.size(), "reference result size mismatch");
    for (std::size_t i = 0; i < result.size(); ++i) {
        require(result[i].id == reference[i].id && std::bit_cast<std::uint32_t>(result[i].score) ==
                std::bit_cast<std::uint32_t>(reference[i].score), "reference result ordering or score bits changed");
    }
}

std::uint64_t fingerprint(std::span<const ScoredRecord> results) {
    std::uint64_t hash = 14'695'981'039'346'656'037ULL;
    for (const auto& result : results) {
        hash = (hash ^ result.id) * 1'099'511'628'211ULL;
        hash = (hash ^ std::bit_cast<std::uint32_t>(result.score)) * 1'099'511'628'211ULL;
    }
    return hash;
}

double prepare_cost(const ColumnBatch& columns, std::span<const Predicate> predicates) {
    if (predicates.empty()) { return 0; }
    constexpr std::size_t repetitions = 16'384;
    std::array<double, 7> samples;
    for (auto& sample : samples) {
        std::size_t observed = 0;
        const auto start = Clock::now();
        for (std::size_t call = 0; call < repetitions; ++call) {
            detail::BoundStorage storage;
            observed += detail::bind_validated(columns, predicates, storage).size();
        }
        const auto stop = Clock::now();
        require(observed == repetitions * predicates.size(), "binding changed predicate count");
        sample = std::chrono::duration<double, std::nano>(stop - start).count() / static_cast<double>(repetitions);
    }
    std::ranges::sort(samples);
    return samples[samples.size() / 2];
}

void field(std::string_view value) {
    std::cout << ",\"";
    for (const auto c : value) { if (c == '"') { std::cout << c; } std::cout << c; }
    std::cout << '"';
}

void sample_queries(const Workload& workload, const ValidatedDataset& snapshot, std::span<const float> query,
                    std::uint64_t data_hash, std::size_t matches, std::span<const Predicate> predicates,
                    std::string_view shape, bool confirmation, const Metadata& metadata) {
    prepare();
    require(count_where(snapshot, predicates, workload.batch_size) == matches, "fixture match count changed");
    const auto reference = execute_scalar_reference(snapshot, query, predicates, workload.k);
    require(reference.size() == workload.k, "reference result count changed");
    const auto result_hash = fingerprint(reference);
    const auto binding_ns = prepare_cost(snapshot.columns(), predicates);
    const auto rejected = workload.rows - matches;
    const auto evaluations = shape == "mixed" ? 3 * matches + 6 * (rejected / 3) + (rejected % 3 == 2 ? 3 : rejected % 3)
                                               : predicates.size() * workload.rows;

    struct Sample { std::size_t mode; Tick elapsed; };
    std::array<std::array<Sample, paths.size()>, iterations> samples;
    for (std::size_t round = 0; round < warmups + iterations; ++round) {
        const auto index = round < warmups ? round : round - warmups;
        const auto first = (index + static_cast<std::size_t>(confirmation)) % paths.size();
        for (std::size_t position = 0; position < paths.size(); ++position) {
            const auto mode = (first + position) % paths.size();
            prepare();
            const auto start = Clock::now();
            const auto result = paths[mode](snapshot, query, predicates, workload.k, workload.batch_size);
            const auto stop = Clock::now();
            exact(result, reference);
            if (round >= warmups) {
                samples[index][position] = {mode, std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count()};
            }
        }
    }
    for (std::size_t round = 0; round < samples.size(); ++round) {
        for (std::size_t position = 0; position < paths.size(); ++position) {
            const auto& sample = samples[round][position];
            std::cout << workload.id << ',' << shape << ',' << (confirmation ? "confirmation" : "primary") << ',' << round
                      << ',' << position << ',' << mode_names[sample.mode] << ',' << sample.elapsed << ',' << workload.rows << ','
                      << workload.dimension << ',' << workload.k << ',' << workload.batch_size << ','
                      << detail::candidate_window_capacity << ',' << matches << ',' << predicates.size() << ',' << evaluations
                      << ',' << (predicates.empty() ? 0 : sizeof(detail::BoundStorage)) << ',' << binding_ns << ',' << seed << ','
                      << data_hash << ',' << result_hash << ',' << warmups << ',' << iterations
                      << ",steady_clock,FE_DFL_ENV_NEAREST_clear_errno0,scalar_std_fma";
            for (const auto* value : {&metadata.compiler, &metadata.build_type, &metadata.optimization_flags, &metadata.cpu,
                                      &metadata.os, &metadata.environment, &metadata.timestamp_utc}) { field(*value); }
            std::cout << '\n';
        }
    }
}

void run(const Workload& workload, const Metadata& metadata, bool confirmation) {
    prepare();
    std::vector<float> query;
    std::size_t matches = 0;
    std::uint64_t data_hash = 0;
    const auto snapshot = [&] {
        const auto source = make_dataset(workload, seed);
        query = source.query;
        matches = source.qualifying;
        data_hash = source.checksum;
        const auto columns = make_columns(source.columns.column<std::int32_t>(0));
        return ValidatedDataset(columns, source.embeddings, source.ids);
    }();
    sample_queries(workload, snapshot, query, data_hash, matches, mixed, "mixed", confirmation, metadata);
    if (workload.id == "N100K-S1" && !confirmation) {
        sample_queries(workload, snapshot, query, data_hash, matches, single, "single", false, metadata);
        sample_queries(workload, snapshot, query, data_hash, matches, late, "late", false, metadata);
        sample_queries(workload, snapshot, query, data_hash, workload.rows, {}, "empty", false, metadata);
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const bool confirmation = argc == 2 && std::string_view(argv[1]) == "--confirm";
        require(argc == 1 || confirmation, "usage: vectorforge_predicate_study [--confirm]");
        const auto metadata = benchmark::metadata();
        benchmark::require_performance_build(metadata, false);
        std::cout.imbue(std::locale::classic());
        std::cout << "cell,shape,run,round,position,mode,elapsed_ns,n,d,k,batch,window,matches,predicates,"
                     "evaluations_derived,storage_bytes,prep_ns,seed,data_fingerprint,result_fingerprint,warmups,iterations,"
                     "clock,fp,provider,compiler,build,flags,cpu,os,environment,utc\n";
        for (const auto& workload : workloads) {
            if (!confirmation || workload.id == "N100K-S1") { run(workload, metadata, confirmation); }
        }
        require(static_cast<bool>(std::cout), "cannot write predicate benchmark CSV");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "predicate study: " << error.what() << '\n';
        return 1;
    }
}
