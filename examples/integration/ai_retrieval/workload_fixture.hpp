#pragma once

#include <vectorforge/column_batch.hpp>
#include <vectorforge/embedding_buffer.hpp>
#include <vectorforge/query_types.hpp>

#include <array>
#include <cfenv>
#include <chrono>
#include <stdexcept>
#include <string>
#include <string_view>

// Deterministic inputs and independent oracle shared by the workload and CUDA experiments.
namespace vectorforge::consumer::fixture {

inline constexpr std::uint64_t seed = 0x56463112CULL;
inline constexpr std::size_t dimension = 128, top_k = 20, batch_size = 1024, query_count = 8;
inline constexpr std::size_t tenant_column = 0, category_column = 1, updated_column = 2, tokens_column = 3;
inline constexpr std::int32_t tenant = 7, category = 2;
inline constexpr std::int64_t cutoff = 1'700'000'000;
struct Cell { std::string_view name; std::size_t rows, matches; };
inline constexpr std::array cells{Cell{"N10K-S1", 10'000, 100}, Cell{"N10K-S90", 10'000, 9'000},
                           Cell{"N100K-S1", 100'000, 1'000}, Cell{"N100K-S90", 100'000, 90'000}};
inline constexpr std::array predicates{Predicate{tenant_column, Comparison::equal, tenant},
                            Predicate{category_column, Comparison::equal, category},
                            Predicate{updated_column, Comparison::greater_equal, cutoff}};
using Query = std::array<float, dimension>;
using Queries = std::array<Query, query_count>;
using Top = std::array<ScoredRecord, top_k>;

inline void require(bool condition, const char* diagnostic) {
    if (!condition) { throw std::runtime_error(diagnostic); }
}

// Explicit SplitMix64 transition, unsigned wraparound and rejection-bounded shuffle.
// No standard-library distribution/shuffle implementation affects generated values.
class Random {
public:
    explicit Random(std::uint64_t initial) : state_(initial) {}
    std::uint64_t next() {
        auto value = (state_ += 0x9E3779B97F4A7C15ULL);
        value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
        value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
        return value ^ (value >> 31);
    }
    std::size_t index(std::size_t bound) {
        const auto wide = static_cast<std::uint64_t>(bound);
        const auto threshold = (std::uint64_t{0} - wide) % wide;
        std::uint64_t value;
        do { value = next(); } while (value < threshold);
        return static_cast<std::size_t>(value % wide);
    }
    float grid() { return static_cast<float>(static_cast<std::int32_t>(next() % 2049) - 1024) / 1024.0F; }
private:
    std::uint64_t state_;
};

// Application-owned oracle metadata, deliberately separate from ColumnBatch access.
struct Metadata {
    RecordID id;
    std::int64_t updated_at;
    std::int32_t tenant_id, category_id, token_count;
};
struct LogicalData {
    std::vector<Metadata> rows;
    std::vector<float> embeddings;
};

struct Fingerprint {
    std::uint64_t value = 14'695'981'039'346'656'037ULL;
    void add(std::uint64_t word) {
        // Canonical little-endian words, independent of structure padding/host layout.
        for (unsigned byte = 0; byte < 8; ++byte) {
            value = (value ^ ((word >> (byte * 8)) & 255U)) * 1'099'511'628'211ULL;
        }
    }
};

NumericConstant field(const Metadata& row, std::size_t column);
template <typename T> bool compare(T value, T constant, Comparison comparison) {
    switch (comparison) {
    case Comparison::less: return value < constant;
    case Comparison::less_equal: return value <= constant;
    case Comparison::greater: return value > constant;
    case Comparison::greater_equal: return value >= constant;
    case Comparison::equal: return value == constant;
    case Comparison::not_equal: return value != constant;
    }
    throw std::invalid_argument("oracle comparison");
}

struct Expected {
    std::size_t count = 0;
    std::int64_t tokens = 0;
    std::array<Top, query_count> ranked;
};

struct Inputs {
    ColumnBatch columns;
    EmbeddingBuffer embeddings;
    std::vector<RecordID> ids;
};

struct Golden {
    Expected expected;
    std::uint64_t data_hash = 0, query_hash = 0;
};

class NearestEnvironment {
public:
    NearestEnvironment() {
        require(std::fegetenv(&previous_) == 0, "cannot save floating-point environment");
        if (std::fesetround(FE_TONEAREST) != 0) {
            (void)std::fesetenv(&previous_);
            throw std::runtime_error("cannot set FE_TONEAREST");
        }
    }
    ~NearestEnvironment() { (void)std::fesetenv(&previous_); }
    NearestEnvironment(const NearestEnvironment&) = delete;
    NearestEnvironment& operator=(const NearestEnvironment&) = delete;
private:
    std::fenv_t previous_;
};

using Tick = std::int64_t;
inline Tick now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

LogicalData generate(const Cell& cell);
void fill_queries(std::span<Query> queries);
Queries query_inputs();

bool matches(const Metadata& row, std::span<const Predicate> filters = predicates);
Top independent_top(const LogicalData& data, const Query& query, std::span<const Predicate> filters,
                    std::size_t match_count);
Expected independent_oracle(const LogicalData& data, const Queries& queries, const Cell& cell);
void exact(std::span<const ScoredRecord> actual, std::span<const ScoredRecord> expected);

Inputs own_inputs(LogicalData&& logical);
Inputs construct_inputs(const Cell& cell);
std::uint64_t query_fingerprint(std::span<const Query> queries);
std::uint64_t result_fingerprint(std::span<const ScoredRecord> results);
std::uint64_t input_fingerprint(const Inputs& inputs);
Golden read_golden(const std::string& path, const Cell& cell);

} // namespace vectorforge::consumer::fixture
