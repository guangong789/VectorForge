#pragma once

#include "vectorforge/batched_executor.hpp"

namespace vectorforge::benchmark {

using TrustedQuery = std::vector<ScoredRecord>(const ValidatedDataset&, std::span<const float>,
                                              std::span<const Predicate>, std::size_t, std::size_t);
TrustedQuery execute_legacy_predicates;

} // namespace vectorforge::benchmark
