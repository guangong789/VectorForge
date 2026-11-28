#pragma once

#include "vectorforge/batch_view.hpp"
#include "vectorforge/query_types.hpp"

#include <array>

namespace vectorforge::detail {

template <ColumnValue T>
struct TypedPredicate {
    const T* data;
    T constant;
    Comparison comparison;

    [[nodiscard]] bool matches(std::size_t row) const noexcept {
        const T value = data[row];
        switch (comparison) {
        case Comparison::less:          return value < constant;
        case Comparison::less_equal:    return value <= constant;
        case Comparison::greater:       return value > constant;
        case Comparison::greater_equal: return value >= constant;
        case Comparison::equal:         return value == constant;
        case Comparison::not_equal:     return value != constant;
        }
        return false; // The entry point validates the operation before binding.
    }
};

using BoundPredicate = std::variant<TypedPredicate<std::int32_t>, TypedPredicate<std::int64_t>, TypedPredicate<float>>;
// Inline space for small trusted predicate lists. Longer
// lists execute the original matcher after validation, without an API limit.
inline constexpr std::size_t bound_predicate_capacity = 4;
using BoundStorage = std::array<BoundPredicate, bound_predicate_capacity>;

// Caller validates the entire list and checks that it fits the supplied array
// before binding. The returned view borrows that array and the column owner.
std::span<const BoundPredicate> bind_validated(const ColumnBatch&, std::span<const Predicate>, BoundStorage&);

inline bool matches_row(const BatchView& batch, std::size_t local, std::span<const BoundPredicate> predicates) {
    const auto row = batch.row_offset() + local; // BatchView already bounded the range.
    for (const auto& predicate : predicates) {
        if (!std::visit([row](const auto& typed) { return typed.matches(row); }, predicate)) { return false; }
    }
    return true;
}

} // namespace vectorforge::detail
