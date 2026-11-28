#include "legacy_executor.hpp"
#include "execution/predicate_evaluation.hpp"
#include "execution/prepared_predicates.hpp"
#include "vectorforge/scalar_reference.hpp"
#include "vectorforge/validated_dataset.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cfenv>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <new>
#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

// The hook belongs to this single-threaded correctness binary only. The
// benchmark has the ordinary allocator. Arm it after all fixture allocations.
namespace allocation {
bool counting = false, fail_one_record = false;
std::size_t calls = 0, failures = 0;
}

void* operator new(std::size_t size) {
    if (allocation::counting) { ++allocation::calls; }
    if (allocation::fail_one_record && size == sizeof(vectorforge::ScoredRecord)) {
        allocation::fail_one_record = false;
        ++allocation::failures;
        throw std::bad_alloc();
    }
    if (auto* memory = std::malloc(size == 0 ? 1 : size)) { return memory; }
    throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* memory) noexcept { std::free(memory); }
void operator delete[](void* memory) noexcept { std::free(memory); }
void operator delete(void* memory, std::size_t) noexcept { std::free(memory); }
void operator delete[](void* memory, std::size_t) noexcept { std::free(memory); }

namespace {
using namespace vectorforge;
using namespace vectorforge::benchmark;
constexpr std::array<TrustedQuery*, 2> paths{execute_batched, execute_legacy_predicates};
constexpr auto tiny = std::numeric_limits<float>::denorm_min();
constexpr auto max_size = std::numeric_limits<std::size_t>::max();
std::size_t queries_checked = 0, matches_checked = 0;

void check(bool good, const char* message, std::source_location where = std::source_location::current()) {
    if (!good) { throw std::runtime_error(std::to_string(where.line()) + ": " + message); }
}

void exact(std::span<const ScoredRecord> actual, std::span<const ScoredRecord> expected) {
    check(actual.size() == expected.size(), "result count changed");
    for (std::size_t i = 0; i < actual.size(); ++i) {
        check(actual[i].id == expected[i].id && std::bit_cast<std::uint32_t>(actual[i].score) ==
              std::bit_cast<std::uint32_t>(expected[i].score), "rank, record identity or score bits changed");
    }
    ++queries_checked;
}

ValidatedDataset fixture(std::size_t rows) {
    const std::array ints{std::numeric_limits<std::int32_t>::min(), std::int32_t{-1}, std::int32_t{0}, std::int32_t{1},
                          std::numeric_limits<std::int32_t>::max()};
    const std::array longs{std::numeric_limits<std::int64_t>::min(), std::int64_t{-1}, std::int64_t{0}, std::int64_t{1},
                           std::numeric_limits<std::int64_t>::max()};
    const std::array floats{-std::numeric_limits<float>::max(), -tiny, -0.0F, 0.0F, tiny, std::numeric_limits<float>::max()};
    std::vector<std::int32_t> a(rows);
    std::vector<std::int64_t> b(rows);
    std::vector<float> c(rows), embeddings(rows);
    std::vector<RecordID> ids(rows);
    for (std::size_t i = 0; i < rows; ++i) {
        a[i] = ints[i % ints.size()];
        b[i] = longs[(i / 2) % longs.size()];
        c[i] = floats[i % floats.size()];
        embeddings[i] = i % 2 == 0 ? tiny : -tiny;
        ids[i] = 1000 - i;
    }
    const ColumnBatch columns({std::move(a), std::move(b), std::move(c)});
    const EmbeddingBuffer buffer(rows, 1, std::move(embeddings));
    return ValidatedDataset(columns, buffer, ids);
}

std::size_t count_and_order(const ValidatedDataset& dataset, std::span<const Predicate> predicates, std::size_t batch_size) {
    const auto& columns = dataset.columns();
    detail::validate_predicates(columns, predicates);
    detail::BoundStorage storage;
    const auto bound = detail::bind_validated(columns, predicates, storage);
    for (std::size_t i = 0; i < bound.size(); ++i) {
        const auto& predicate = predicates[i];
        std::visit([&]<ColumnValue T>(T constant) {
            const auto& typed = std::get<detail::TypedPredicate<T>>(bound[i]);
            check(typed.data == columns.column<T>(predicate.column_index).data() &&
                  typed.constant == constant && typed.comparison == predicate.comparison,
                  "binding changed predicate order, column or comparison");
        }, predicate.constant);
    }
    std::vector<std::size_t> original, prepared;
    for (std::size_t offset = 0; offset < columns.row_count();) {
        const auto batch = make_batch(columns, dataset.embeddings(), offset, batch_size);
        for (std::size_t local = 0; local < batch.row_count(); ++local) {
            if (detail::matches_row(batch, local, predicates)) { original.push_back(batch.global_row(local)); }
            if (detail::matches_row(batch, local, bound)) { prepared.push_back(batch.global_row(local)); }
            ++matches_checked;
        }
        offset += batch.row_count();
    }
    check(original == prepared, "ordered candidate membership changed");
    return original.size();
}

void matcher_and_query() {
    const auto dataset = fixture(69), empty = fixture(0);
    const std::array query{0.25F};
    const std::array operations{Comparison::less, Comparison::less_equal, Comparison::greater,
                                Comparison::greater_equal, Comparison::equal, Comparison::not_equal};
    const auto compare = [&](const ValidatedDataset& data, std::span<const Predicate> predicates) {
        for (const auto batch_size : std::array<std::size_t, 5>{1, 7, 32, 33, max_size}) {
            const auto count = count_and_order(data, predicates, batch_size);
            const auto all = execute_scalar_reference(data, query, predicates, max_size);
            check(all.size() == count, "candidate count differs from independent reference");
            for (const auto k : std::array<std::size_t, 3>{0, 3, max_size}) {
                const auto expected = std::span(all).first(std::min(k, all.size()));
                for (const auto path : paths) { exact(path(data, query, predicates, k, batch_size), expected); }
            }
        }
    };
    for (const auto op : operations) {
        for (const auto value : {std::numeric_limits<std::int32_t>::min(), std::int32_t{0}, std::numeric_limits<std::int32_t>::max()}) {
            compare(dataset, std::array{Predicate{0, op, value}});
        }
        for (const auto value : {std::numeric_limits<std::int64_t>::min(), std::int64_t{0}, std::numeric_limits<std::int64_t>::max()}) {
            compare(dataset, std::array{Predicate{1, op, value}});
        }
        for (const auto value : {-tiny, -0.0F, 0.0F, tiny}) { compare(dataset, std::array{Predicate{2, op, value}}); }
    }
    const Predicate yes{0, Comparison::greater_equal, std::numeric_limits<std::int32_t>::min()};
    const Predicate no{1, Comparison::less, std::numeric_limits<std::int64_t>::min()};
    const Predicate positive{2, Comparison::greater_equal, -0.0F};
    compare(dataset, {});
    compare(dataset, std::array{yes, positive, positive, yes});
    compare(dataset, std::array{no, positive});
    compare(dataset, std::array{yes, positive, no});
    compare(empty, std::array{yes, positive});
    for (const auto length : {5U, 19U}) {
        const std::vector<Predicate> long_list(length, positive);
        const auto long_expected = execute_scalar_reference(dataset, query, long_list, 20);
        for (const auto batch : std::array<std::size_t, 2>{7, max_size}) {
            for (const auto path : paths) { exact(path(dataset, query, long_list, 20, batch), long_expected); }
        }
    }
}

template <typename Exception, typename Call>
std::string error(Call call) {
    try { call(); }
    catch (const Exception& exception) { return exception.what(); }
    throw std::runtime_error("expected query exception");
}

void validation() {
    auto source = fixture(5);
    const auto dataset = std::move(source);
    const std::array query{1.0F};
    constexpr auto nan = std::numeric_limits<float>::quiet_NaN();
    const std::array bad_query{nan};
    const Predicate no{0, Comparison::less, std::numeric_limits<std::int32_t>::min()};
    const Predicate bad_op{99, static_cast<Comparison>(99), nan};
    const Predicate bad_index{99, Comparison::equal, nan};
    const Predicate bad_type{0, Comparison::equal, nan};
    const Predicate bad_constant{2, Comparison::equal, nan};
    for (const auto k : {0U, 3U}) {
        for (const auto path : paths) {
            check(error<std::invalid_argument>([&] { (void)path(source, bad_query, {}, k, 0); }) ==
                  "batch size must be positive", "batch size precedes a moved-from snapshot");
            check(error<std::logic_error>([&] { (void)path(source, bad_query, {}, k, 1); }).find("moved-from") != std::string::npos,
                  "snapshot access precedes query validation");
            const std::array bad{bad_op, bad_constant};
            check(error<std::invalid_argument>([&] { (void)path(dataset, bad_query, bad, k, 1); }) ==
                  "batched query inputs must be finite", "query validation precedes predicates");
            check(error<std::invalid_argument>([&] { (void)path(dataset, query, bad, k, 1); }) ==
                  "unsupported predicate comparison", "operator precedes bad index and constant");
            const std::array index{no, bad_index, bad_op};
            (void)error<std::out_of_range>([&] { (void)path(dataset, query, index, k, 1); });
            const std::array type{no, bad_type, bad_op};
            check(error<std::invalid_argument>([&] { (void)path(dataset, query, type, k, 1); }) ==
                  "column access type does not match stored type", "column type precedes bad constant and later operator");
            const std::array constant{no, bad_constant, bad_op};
            check(error<std::invalid_argument>([&] { (void)path(dataset, query, constant, k, 1); }) ==
                  "predicate constant must be finite", "unreachable predicate is still validated");
            const std::array beyond_capacity{no, no, no, no, bad_constant};
            check(error<std::invalid_argument>([&] { (void)path(dataset, query, beyond_capacity, k, 1); }) ==
                  "predicate constant must be finite", "fallback validates beyond inline capacity");
        }
    }
}

void raw_validation_order() {
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    const ColumnBatch good({std::vector<float>{1, 1}}), bad({std::vector<float>{1, nan}});
    const EmbeddingBuffer embeddings(2, 1, {nan, 1});
    const std::array<RecordID, 2> duplicates{1, 1};
    const std::array query{1.0F};
    const std::array invalid{Predicate{99, Comparison::equal, 1.0F}};
    for (const auto k : {0U, 3U}) {
        const auto call = [&](const ColumnBatch& columns, std::span<const RecordID> ids,
                              std::span<const float> q, std::span<const Predicate> filters, std::size_t batch) {
            (void)execute_batched(columns, embeddings, ids, q, filters, k, batch);
        };
        check(error<std::invalid_argument>([&] { call(bad, {}, {}, invalid, 0); }) ==
              "batch size must be positive", "raw batch size precedes row alignment");
        check(error<std::invalid_argument>([&] { call(bad, {}, {}, invalid, 1); }) ==
              "features, embeddings and Record IDs must have equal row counts", "raw row alignment precedes query");
        check(error<std::invalid_argument>([&] { call(bad, duplicates, {}, invalid, 1); }) ==
              "query must match the positive embedding dimension", "raw query precedes column validation");
        check(error<std::invalid_argument>([&] { call(bad, duplicates, query, invalid, 1); }) ==
              "batched query inputs must be finite", "raw columns precede predicates");
        (void)error<std::out_of_range>([&] { call(good, duplicates, query, invalid, 1); });
        check(error<std::invalid_argument>([&] { call(good, duplicates, query, {}, 1); }) ==
              "Record IDs must be unique", "raw IDs precede embeddings");
    }
}

void short_circuit_order() {
#if defined(__x86_64__) || defined(_M_X64)
    // A comparison with a subnormal can set the x86 denormal-operand status
    // bit. Use that effect to observe whether a later predicate was evaluated.
    const ColumnBatch columns({std::vector<std::int32_t>{0}, std::vector<float>{tiny}});
    const EmbeddingBuffer embeddings(1, 1, {1});
    const std::array<RecordID, 1> ids{1};
    const ValidatedDataset dataset(columns, embeddings, ids);
    const Predicate reject{0, Comparison::equal, std::int32_t{1}}, denormal{1, Comparison::greater, 0.0F};
    const std::array early{reject, denormal}, late{denormal, reject};
    const std::array query{1.0F};
    const auto original = _mm_getcsr();
    const auto observe = [&](TrustedQuery* path, std::span<const Predicate> filters) {
        _mm_setcsr(0x1f80U); // Mask exceptions, clear status, disable DAZ/FTZ.
        const auto result = path(dataset, query, filters, 1, 1);
        const auto status = _mm_getcsr();
        _mm_setcsr(original);
        check(result.empty(), "short-circuit fixture returned a row");
        return (status & 2U) != 0;
    };
    const bool observable = observe(execute_legacy_predicates, late);
    for (const auto path : paths) {
        check(!observe(path, early) && observe(path, late) == observable, "AND evaluation order changed");
    }
    std::cout << "short_circuit_denormal_observable=" << observable << '\n';
#endif
}

void allocations() {
    const ColumnBatch columns({std::vector<std::int32_t>{1, 1, 1}});
    const std::array<RecordID, 3> ids{3, 2, 1};
    const std::array query{2.0F};
    const std::array all{Predicate{0, Comparison::equal, std::int32_t{1}}};
    const std::array none{Predicate{0, Comparison::equal, std::int32_t{0}}};
    const auto largest = std::numeric_limits<float>::max();
    const EmbeddingBuffer buffer(3, 1, {1, 1, 1});
    const ValidatedDataset normal(columns, buffer, ids);
    for (const auto path : paths) {
        for (const auto k : {0U, 1U}) {
            for (const auto* filters : {&all, &none}) {
                allocation::calls = 0;
                allocation::counting = true;
                const auto result = path(normal, query, *filters, k, 3);
                allocation::counting = false;
                const auto expected = k == 0 || filters == &none ? 0U : 1U;
                check(allocation::calls == expected && result.size() == expected, "unexpected preparation allocation");
            }
        }
        const std::array fallback_none{none[0], none[0], none[0], none[0], none[0]};
        allocation::calls = 0;
        allocation::counting = true;
        const auto fallback = path(normal, query, fallback_none, 1, 3);
        allocation::counting = false;
        check(allocation::calls == 0 && fallback.empty(), "long-list fallback adds allocation");
        for (const bool first_overflows : {false, true}) {
            const EmbeddingBuffer bad(3, 1, first_overflows ? std::vector<float>{largest, 1, 1}
                                                            : std::vector<float>{1, largest, 1});
            const ValidatedDataset dataset(columns, bad, ids);
            (void)error<std::overflow_error>([&] { (void)path(dataset, query, all, 1, 3); });
            check(path(dataset, query, none, 1, 3).empty(), "filtered overflow was evaluated");
            allocation::failures = 0;
            allocation::fail_one_record = true;
            bool correct = false;
            try { (void)path(dataset, query, all, 1, 3); }
            catch (const std::bad_alloc&) { correct = !first_overflows; }
            catch (const std::overflow_error&) { correct = first_overflows; }
            allocation::fail_one_record = false;
            check(correct && allocation::failures == (first_overflows ? 0U : 1U), "heap allocation/overflow priority changed");
        }
    }
}

int floating_point(bool expect_provider) {
    const auto dataset = fixture(69);
    const std::array query{0.25F};
    const std::array filters{Predicate{2, Comparison::greater_equal, -0.0F}};
    std::fenv_t before;
    check(std::fegetenv(&before) == 0, "save caller fenv");
    const int saved_errno = errno;
    bool provider_observed = false;
    for (const auto rounding : {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
        const auto reset = [&] {
            check(std::fesetenv(FE_DFL_ENV) == 0 && std::fesetround(rounding) == 0 &&
                  std::feraiseexcept(FE_DIVBYZERO) == 0, "initialize test FP environment");
            errno = E2BIG;
        };
        const auto state = [] {
            const auto error_code = errno;
            unsigned mxcsr = 0;
#if defined(__x86_64__) || defined(_M_X64)
            mxcsr = _mm_getcsr();
#endif
            return std::array{static_cast<unsigned>(error_code), static_cast<unsigned>(std::fetestexcept(FE_ALL_EXCEPT)),
                              static_cast<unsigned>(std::fegetround()), mxcsr};
        };
        reset();
        const auto reference = execute_scalar_reference(dataset, query, filters, 69);
        reset();
        const auto baseline = paths[0](dataset, query, filters, 69, 33);
        const auto original = state();
        if (rounding == FE_TONEAREST) { provider_observed = original[0] == ERANGE; }
        exact(baseline, reference);
        for (const auto path : std::span(paths).subspan(1)) {
            reset();
            const auto actual = path(dataset, query, filters, 69, 33);
            check(state() == original, "errno, FP flags, rounding or MXCSR changed");
            exact(actual, reference);
        }
    }
    check(std::fesetenv(&before) == 0, "restore caller fenv");
    errno = saved_errno;
    if (expect_provider && !provider_observed) {
        std::cout << "SKIP: substituted fmaf range effect unavailable\n";
        return 77;
    }
    std::cout << "provider_range_effect=" << provider_observed << '\n';
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const bool expect_provider = argc == 2 && std::string_view(argv[1]) == "--check-provider";
        check(argc == 1 || expect_provider, "use --check-provider with the substituted fmaf fixture");
        matcher_and_query();
        validation();
        raw_validation_order();
        short_circuit_order();
        allocations();
        if (const auto status = floating_point(expect_provider); status != 0) { return status; }
        std::cout << "PASS query_comparisons=" << queries_checked << " row_decisions=" << matches_checked
                  << " bound_storage_bytes=" << sizeof(detail::BoundStorage) << '\n';
        return 0;
    } catch (const std::exception& exception) {
        allocation::counting = false;
        allocation::fail_one_record = false;
        std::cerr << "predicate checks: " << exception.what() << '\n';
        return 1;
    }
}
