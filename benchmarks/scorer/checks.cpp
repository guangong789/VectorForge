#include "scoring.hpp"
#include "vectorforge/query_types.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cfenv>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <utility>

#include <xmmintrin.h>

namespace vectorforge::benchmark::scorer {
namespace {

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template<class Exception, class Function>
void rejects(Function call) {
    try { call(); }
    catch (const Exception&) { return; }
    throw std::runtime_error("expected experimental input error");
}

struct Environment {
    std::fenv_t state{};
    int error = errno;

    Environment() { require(std::fegetenv(&state) == 0, "save FP environment"); }
    ~Environment() { (void)std::fesetenv(&state); errno = error; }
    Environment(const Environment&) = delete;
    Environment& operator=(const Environment&) = delete;
};

enum class Mode { baseline, native, gather, prepacked, temporary };
constexpr std::array modes{Mode::baseline, Mode::native, Mode::gather, Mode::prepacked, Mode::temporary};
constexpr std::array names{"V0", "V1", "V2", "V3-P1", "V3-P2"};
constexpr float canary = -777.25F;

struct Observation {
    std::array<float, capacity> scores;
    std::size_t prefix = 0;
    int flags = 0, error = 0;
    unsigned csr = 0;
    unsigned short x87_flags = 0;
};

Observation observe(Mode mode, const EmbeddingBuffer& embeddings, std::span<const float> query,
                    std::span<const std::size_t> rows, const std::fenv_t& start, bool prepack = true) {
    std::vector<float> scratch(packed_size(embeddings.dimension(), rows.size()), canary);
    if (mode == Mode::prepacked && prepack) { pack(embeddings, rows, scratch); }
    Observation result;
    result.scores.fill(canary);
    const auto output = std::span(result.scores).first(rows.size());
    require(std::fesetenv(&start) == 0, "restore test starting FP state");
    errno = E2BIG;
    switch (mode) {
    case Mode::baseline: result.prefix = detail::score_candidates(embeddings, query, rows, output); break;
    case Mode::native: result.prefix = native_scalar(embeddings, query, rows, output); break;
    case Mode::gather: result.prefix = detail::score_candidates_auto(embeddings, query, rows, output); break;
    case Mode::prepacked: result.prefix = prepacked_scores(embeddings, query, rows, output, scratch); break;
    case Mode::temporary: result.prefix = pack_and_score(embeddings, query, rows, output, scratch); break;
    }
    result.error = errno;
    result.csr = _mm_getcsr();
    asm volatile("fnstsw %0" : "=am"(result.x87_flags));
    result.x87_flags &= 0x3fU;
    result.flags = std::fetestexcept(FE_ALL_EXCEPT);
    return result;
}

void equivalent(const Observation& expected, const Observation& actual) {
    require(expected.prefix == actual.prefix, "candidate failure prefix changed");
    for (std::size_t i = 0; i < expected.scores.size(); ++i) {
        require(std::bit_cast<std::uint32_t>(expected.scores[i]) == std::bit_cast<std::uint32_t>(actual.scores[i]),
                "score bits, association or unwritten suffix changed");
    }
    require(expected.flags == actual.flags && expected.csr == actual.csr && expected.x87_flags == actual.x87_flags,
            "FP flags or MXCSR controls changed");
}

std::vector<RecordID> ranking(const Observation& result, std::span<const std::size_t> rows) {
    std::vector<ScoredRecord> ranked;
    for (std::size_t i = 0; i < result.prefix; ++i) { ranked.push_back({1000 - rows[i], result.scores[i]}); }
    std::sort(ranked.begin(), ranked.end(), [](const ScoredRecord& a, const ScoredRecord& b) {
        return a.score > b.score || (a.score == b.score && a.id < b.id);
    });
    std::vector<RecordID> ids;
    for (const auto& record : ranked) { ids.push_back(record.id); }
    return ids;
}

struct Checks {
    std::size_t comparisons = 0;

    Observation compare(const EmbeddingBuffer& buffer, std::span<const float> query, std::span<const std::size_t> rows,
                        const std::fenv_t& start, std::size_t expected_prefix, bool prepack = true) {
        const auto baseline = observe(Mode::baseline, buffer, query, rows, start, prepack);
        require(baseline.prefix == expected_prefix, "incorrect V0 fixture prefix");
        for (std::size_t i = baseline.prefix; i < baseline.scores.size(); ++i) {
            require(baseline.scores[i] == canary, "V0 wrote a failing lane or suffix");
        }
        for (const auto mode : std::span(modes).subspan(1)) {
            const auto actual = observe(mode, buffer, query, rows, start, prepack);
            equivalent(baseline, actual);
            require(baseline.error == actual.error, "errno differed outside the provider counterexample");
            require(ranking(baseline, rows) == ranking(actual, rows), "Top-K ordering changed");
            ++comparisons;
        }
        return baseline;
    }
};

void numerics_and_bounds(Checks& checks, const std::fenv_t& start) {
    constexpr float big = 0x1p24F;
    std::vector<float> values;
    for (std::size_t row = 0; row < 37; ++row) {
        const std::array features = row % 2 == 0 ? std::array{big, 1.0F, -big, 0.0F}
                                                : std::array{1.0F, 0x1p-24F, 0.0F, 0.0F};
        values.insert(values.end(), features.begin(), features.end());
    }
    const EmbeddingBuffer buffer(37, 4, std::move(values));
    const std::array query{1.0F, 1.0F, 1.0F, 0.25F};
    std::array<std::size_t, capacity> rows;
    for (std::size_t i = 0; i < rows.size(); ++i) { rows[i] = (36 + i * 12) % 37; }
    for (const auto width : {0U, 1U, 7U, 8U, 9U, 15U, 16U, 31U, 32U}) {
        const auto result = checks.compare(buffer, query, std::span(rows).first(width), start, width);
        if (width >= 2) {
            require(result.scores[0] == 0 && result.scores[1] == 1, "cancellation/nearest-round fixture changed");
        }
    }
    std::array<float, lanes * 4 + 2> scratch;
    scratch.fill(canary);
    pack(buffer, std::span(rows).first(9), std::span(scratch).subspan(1));
    require(scratch.front() == canary && scratch.back() == canary, "pack wrote outside the full group");
    for (std::size_t lane = 0; lane < lanes; ++lane) {
        for (std::size_t feature = 0; feature < query.size(); ++feature) {
            require(scratch[1 + feature * lanes + lane] == buffer.row(rows[lane])[feature], "packing lane association");
        }
    }
    rejects<std::invalid_argument>([&] { pack(buffer, std::span(rows).first(8), {}); });
    rejects<std::invalid_argument>([] { (void)packed_size(1, capacity + 1); });
    rejects<std::invalid_argument>([] { (void)packed_size(std::numeric_limits<std::size_t>::max(), capacity); });
    auto invalid = rows;
    invalid[7] = buffer.row_count();
    rejects<std::out_of_range>([&] { pack(buffer, std::span(invalid).first(8), std::span(scratch).subspan(1)); });

    constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(float);
    require(detail::simd_row_addressable(limit, 1) && !detail::simd_row_addressable(limit + 1, 1) &&
            !detail::simd_row_addressable(0, 0) && !detail::simd_row_addressable(0, std::numeric_limits<std::size_t>::max()),
            "signed gather byte-address boundary");
}

void failures(Checks& checks, const std::fenv_t& start) {
    const auto largest = std::numeric_limits<float>::max();
    const auto tiny = std::numeric_limits<float>::denorm_min();
    const std::array query{2.0F, 0.5F, 2.0F};
    std::array<std::size_t, 17> rows;
    std::iota(rows.begin(), rows.end(), 0);
    for (const auto failed : {1U, 9U, 16U}) {
        for (const bool multiple : {false, true}) {
            std::vector<float> values(rows.size() * query.size(), 0);
            values[failed * query.size() + 2] = largest;
            if (failed + 2 < rows.size()) {
                values[(failed + 1) * query.size() + 1] = tiny; // Speculative underflow in SIMD.
                if (multiple) { values[(failed + 2) * query.size()] = largest; } // Later row, earlier dim.
            }
            const EmbeddingBuffer buffer(rows.size(), query.size(), std::move(values));
            checks.compare(buffer, query, rows, start, failed);
            if (failed == 1) {
                auto invalid = rows;
                invalid[3] = buffer.row_count();
                checks.compare(buffer, query, invalid, start, failed, false);
            }
        }
    }
}

int provider_gate(Checks& checks, const std::fenv_t& start, bool expect_provider) {
    const auto tiny = std::numeric_limits<float>::denorm_min();
    const EmbeddingBuffer subnormal(8, 1, {tiny, -tiny, tiny, -tiny, tiny, -tiny, tiny, -tiny});
    const std::array<std::size_t, 8> rows{0, 1, 2, 3, 4, 5, 6, 7};
    const std::array one{1.0F}, quarter{0.25F};
    checks.compare(subnormal, one, rows, start, rows.size());
    const auto baseline = observe(Mode::baseline, subnormal, quarter, rows, start);
    require(baseline.prefix == rows.size() && std::bit_cast<std::uint32_t>(baseline.scores[1]) == 0x8000'0000U &&
            std::bit_cast<std::uint32_t>(baseline.scores[0]) == 0 && ranking(baseline, rows).front() == 993,
            "baseline signed zero/tie fixture changed");
    if (expect_provider && (baseline.error != ERANGE || !native_supported())) {
        std::cout << "SKIP: substituted generic fmaf or guarded native execution unavailable\n";
        return 77;
    }
    for (const auto mode : std::span(modes).subspan(1)) {
        const auto actual = observe(mode, subnormal, quarter, rows, start);
        equivalent(baseline, actual);
        require(actual.error == (expect_provider ? E2BIG : baseline.error), "unexpected underflow errno gate");
        require(ranking(baseline, rows) == ranking(actual, rows), "signed-zero ranking changed");
        std::cout << "G4 " << names[static_cast<std::size_t>(mode)] << " score_bits=equal flags=equal V0_errno="
                  << baseline.error << " observed_errno=" << actual.error << '\n';
        ++checks.comparisons;
    }
    // A failing group's replay can recover a provider effect from a preceding
    // lane in that group, but cannot recover effects skipped by a successful
    // earlier vector group (or any native V1 arithmetic).
    std::array<std::size_t, 16> failing_rows;
    std::iota(failing_rows.begin(), failing_rows.end(), 0);
    const std::array overflow_query{0.25F, 2.0F};
    for (const auto preceding : {0U, 8U}) {
        std::vector<float> values(failing_rows.size() * overflow_query.size(), 0);
        values[2 * preceding] = tiny;
        values[2 * 9 + 1] = std::numeric_limits<float>::max();
        const EmbeddingBuffer mixed(failing_rows.size(), overflow_query.size(), std::move(values));
        const auto original = observe(Mode::baseline, mixed, overflow_query, failing_rows, start);
        require(original.prefix == 9 && (!expect_provider || original.error == ERANGE), "provider replay fixture changed");
        for (const auto mode : std::span(modes).subspan(1)) {
            const auto actual = observe(mode, mixed, overflow_query, failing_rows, start);
            equivalent(original, actual);
            const auto expected = expect_provider && (mode == Mode::native || preceding == 0) ? E2BIG : original.error;
            require(actual.error == expected, "failing group provider replay semantics changed");
            ++checks.comparisons;
        }
    }
    return 0;
}

void fallback(Checks& checks) {
    const EmbeddingBuffer buffer(8, 1, std::vector<float>(8, 1));
    const std::array<std::size_t, 8> rows{0, 1, 2, 3, 4, 5, 6, 7};
    const std::array one{1.0F};
    for (const auto round : {FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
        require(std::fesetenv(FE_DFL_ENV) == 0 && std::fesetround(round) == 0 && !native_supported(),
                "non-nearest rounding must select V0");
        std::fenv_t start;
        require(std::fegetenv(&start) == 0, "save rounding fallback state");
        checks.compare(buffer, one, rows, start, rows.size());
    }
    for (const auto mask : {0x8000U, 0x40U, 0x8040U}) {
        require(std::fesetenv(FE_DFL_ENV) == 0, "reset to clear default FP state");
        _mm_setcsr(_mm_getcsr() | mask);
        require(!native_supported(), "FTZ/DAZ must select V0");
        std::fenv_t start;
        require(std::fegetenv(&start) == 0, "save FTZ/DAZ fallback state");
        checks.compare(buffer, one, rows, start, rows.size());
    }
    require(std::fesetenv(FE_DFL_ENV) == 0, "reset FP state before mask check");
    const auto saved = _mm_getcsr();
    _mm_setcsr(saved & ~0x80U); // Clear pending flags; check eligibility only.
    const auto allows_traps = native_supported();
    _mm_setcsr(saved);
    require(!allows_traps, "unmasked invalid exception must select V0");
}

} // namespace

int check(bool expect_provider) {
    const Environment restore;
    require(std::fesetenv(FE_DFL_ENV) == 0, "establish default FP environment");
    const auto native = native_supported();
    require(std::feraiseexcept(FE_DIVBYZERO) == 0, "seed sticky FP flag");
    std::fenv_t start;
    require(std::fegetenv(&start) == 0, "save default test FP state");
    Checks checks;
    numerics_and_bounds(checks, start);
    failures(checks, start);
    if (const auto status = provider_gate(checks, start, expect_provider); status != 0) { return status; }
    fallback(checks);
    std::cout << "PASS comparisons=" << checks.comparisons << " native=" << native
              << " provider_substitution=" << expect_provider << '\n';
    return 0;
}

} // namespace vectorforge::benchmark::scorer
