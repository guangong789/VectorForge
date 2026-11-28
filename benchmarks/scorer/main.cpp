#include "scoring.hpp"
#include "benchmark.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cfenv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <locale>
#include <numeric>
#include <stdexcept>
#include <utility>

#include <xmmintrin.h>

namespace {
using namespace vectorforge;
namespace study = benchmark::scorer;
constexpr std::uint64_t seed = 0x56463112CULL;
constexpr std::size_t rows = 100'000, dimension = 128, batch = 1024;
constexpr std::size_t warmup = 2, iterations = 12, repeats = 24;
constexpr std::array modes{"V0", "V1", "V2", "V3-P1", "V3-P2", "V3-P3"};

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

void field(std::string_view value) {
    std::cout << ",\"";
    for (const auto c : value) {
        if (c == '"') { std::cout << c; }
        std::cout << c;
    }
    std::cout << '"';
}

struct Window {
    std::vector<std::size_t> rows;
    std::vector<float> packed;
    std::array<float, study::capacity> expected{}, output{};
};

enum class Layout { dense_actual, sparse_actual, sparse_full };

std::vector<Window> selection(const benchmark::Dataset& source, Layout layout) {
    std::vector<Window> windows;
    Window pending;
    const auto flags = source.columns.column<std::int32_t>(0);
    const auto flush = [&] {
        if (pending.rows.empty()) { return; }
        windows.push_back(std::move(pending));
        pending = Window{};
    };
    for (std::size_t row = 0; row < flags.size(); ++row) {
        const auto block = row / batch;
        if (layout == Layout::dense_actual && block != 1 && block != 31 && block != 63 && block != 96) { continue; }
        if (flags[row] != 0) {
            pending.rows.push_back(row);
            if (pending.rows.size() == study::capacity) { flush(); }
        }
        if (layout != Layout::sparse_full && ((row + 1) % batch == 0 || row + 1 == flags.size())) { flush(); }
    }
    return windows;
}

void run(Layout layout, const benchmark::Metadata& meta, bool confirmation) {
    const bool dense = layout == Layout::dense_actual;
    const auto cell = dense ? "dense-actual" : layout == Layout::sparse_actual ? "sparse-actual" : "sparse-full";
    const benchmark::Workload workload{cell, rows, dimension, dense ? 90U : 1U, 20, batch};
    const auto source = benchmark::make_dataset(workload, seed);
    auto windows = selection(source, layout);
    std::vector<float> scratch(study::packed_size(dimension, study::capacity));
    std::size_t candidates = 0, packed_candidates = 0, partial = 0, tails = 0;
    std::uint64_t window_hash = 14'695'981'039'346'656'037ULL;
    std::uint64_t result_hash = window_hash;
    const Window* last_packed = nullptr;
    for (auto& window : windows) {
        const auto size = window.rows.size();
        candidates += size;
        packed_candidates += size - size % study::lanes;
        partial += size != study::capacity;
        tails += size % study::lanes != 0;
        window_hash = (window_hash ^ size) * 1'099'511'628'211ULL;
        for (const auto row : window.rows) { window_hash = (window_hash ^ row) * 1'099'511'628'211ULL; }
        window.packed.resize(study::packed_size(dimension, size));
        study::pack(source.embeddings, window.rows, window.packed);
        if (!window.packed.empty()) { last_packed = &window; }
        const auto scores = std::span(window.expected).first(size);
        require(detail::score_candidates(source.embeddings, source.query, window.rows, scores) == size,
                "unexpected reference overflow");
        for (const auto score : scores) {
            result_hash = (result_hash ^ std::bit_cast<std::uint32_t>(score)) * 1'099'511'628'211ULL;
        }
    }
    require(last_packed != nullptr, "no full SIMD group");
    if (layout == Layout::sparse_actual) { require(candidates == source.qualifying, "sparse windows lost matches"); }

    struct Sample { std::size_t round, position, mode; std::int64_t elapsed; };
    std::vector<Sample> samples;
    samples.reserve(modes.size() * iterations);
    for (std::size_t round = 0; round < warmup + iterations; ++round) {
        const auto cycle = round < warmup ? round : round - warmup;
        for (std::size_t position = 0; position < modes.size(); ++position) {
            const auto offset = cycle % modes.size();
            const auto mode = confirmation ? (2 * modes.size() - 1 - offset - position) % modes.size()
                                           : (offset + position) % modes.size();
            require(std::fesetenv(FE_DFL_ENV) == 0 && study::native_supported(), "benchmark FP environment changed");
            errno = 0;
            const auto start = std::chrono::steady_clock::now();
            for (std::size_t repeat = 0; repeat < repeats; ++repeat) {
                for (auto& window : windows) {
                    const auto size = window.rows.size();
                    const auto output = std::span(window.output).first(size);
                    std::size_t done = size;
                    switch (mode) {
                    case 0: done = detail::score_candidates(source.embeddings, source.query, window.rows, output); break;
                    case 1: done = study::native_scalar(source.embeddings, source.query, window.rows, output); break;
                    case 2: done = detail::score_candidates_auto(source.embeddings, source.query, window.rows, output); break;
                    case 3: done = study::prepacked_scores(source.embeddings, source.query, window.rows, output, window.packed); break;
                    case 4: done = study::pack_and_score(source.embeddings, source.query, window.rows, output, scratch); break;
                    case 5: study::pack(source.embeddings, window.rows, scratch); break;
                    }
                    require(done == size, "unexpected measured overflow");
                }
            }
            const auto stop = std::chrono::steady_clock::now();
            if (mode == 5) {
                require(std::ranges::equal(last_packed->packed, std::span(scratch).first(last_packed->packed.size())),
                        "packing-only scratch mismatch");
            } else {
                for (const auto& window : windows) {
                    for (std::size_t i = 0; i < window.rows.size(); ++i) {
                        require(std::bit_cast<std::uint32_t>(window.output[i]) == std::bit_cast<std::uint32_t>(window.expected[i]),
                                "measured score differs from V0");
                    }
                }
            }
            if (round >= warmup) {
                const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count();
                samples.push_back({cycle, position, mode, elapsed});
            }
        }
    }
    for (const auto& sample : samples) {
        std::cout << cell << ',' << (confirmation ? "confirmation" : "primary") << ',' << sample.round << ','
                  << sample.position << ',' << modes[sample.mode] << ',' << sample.elapsed << ',' << rows << ',' << dimension
                  << ',' << batch << ',' << study::capacity << ',' << windows.size() << ',' << partial << ',' << tails
                  << ',' << candidates << ',' << packed_candidates << ',' << candidates * dimension * sizeof(float)
                  << ',' << scratch.size() * sizeof(float) << ',' << packed_candidates * dimension * sizeof(float)
                  << ',' << repeats << ',' << warmup << ',' << iterations << ',' << seed << ',' << source.checksum << ','
                  << window_hash << ',' << result_hash << ",steady_clock,FE_DFL_ENV_NEAREST_masked_FTZ_DAZ_off";
        for (const auto* value : {&meta.compiler, &meta.build_type, &meta.optimization_flags, &meta.cpu, &meta.os,
                                  &meta.environment, &meta.timestamp_utc}) { field(*value); }
        std::cout << '\n';
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--check") { return study::check(false); }
        if (argc == 2 && std::string_view(argv[1]) == "--check-provider") { return study::check(true); }
        const bool confirmation = argc == 2 && std::string_view(argv[1]) == "--confirm";
        require(argc == 1 || confirmation, "usage: vectorforge_scorer_study [--confirm | --check | --check-provider]");
        require(std::fesetenv(FE_DFL_ENV) == 0, "cannot establish benchmark FP environment");
        if (!study::native_supported()) {
            std::cerr << "SKIP: existing AVX2/FMA platform, ISA/OS, or FP gate rejected host\n";
            return 77;
        }
        const auto meta = benchmark::metadata();
        benchmark::require_performance_build(meta, false);
        std::cout.imbue(std::locale::classic());
        std::cout << "cell,run,round,position,mode,elapsed_ns,n,d,batch,window,windows,partial_windows,non_eight_windows,"
                     "candidates,packed_candidates,selected_embedding_bytes,scratch_bytes,prepacked_bytes,repeats,warmup,"
                     "iterations,seed,data_fingerprint,window_fingerprint,result_fingerprint,clock,fp,compiler,build,flags,"
                     "cpu,os,environment,utc\n";
        run(Layout::dense_actual, meta, confirmation);
        if (!confirmation) {
            run(Layout::sparse_actual, meta, false);
            run(Layout::sparse_full, meta, false);
        }
        require(static_cast<bool>(std::cout), "cannot write scorer CSV");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "scorer study: " << error.what() << '\n';
        return 1;
    }
}
