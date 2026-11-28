#include "prepared_predicates.hpp"

namespace vectorforge::detail {

std::span<const BoundPredicate> bind_validated(const ColumnBatch& columns, std::span<const Predicate> predicates,
                                               BoundStorage& storage) {
    const auto bound = std::span(storage).first(predicates.size());
    for (std::size_t i = 0; i < predicates.size(); ++i) {
        const auto& predicate = predicates[i];
        bound[i] = std::visit([&]<ColumnValue T>(T constant) -> BoundPredicate {
            return TypedPredicate<T>{columns.column<T>(predicate.column_index).data(), constant, predicate.comparison};
        }, predicate.constant);
    }
    return bound;
}

} // namespace vectorforge::detail
