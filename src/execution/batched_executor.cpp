#include "vectorforge/batched_executor.hpp"

#include "scoring/candidate_scoring.hpp"
#include "predicate_evaluation.hpp"
#include "prepared_predicates.hpp"
#include "vectorforge/batch_view.hpp"
#include "vectorforge/validated_dataset.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

#ifdef VECTORFORGE_PREDICATE_STUDY
#include "legacy_executor.hpp"
#endif

#ifdef VECTORFORGE_STAGE_MEASUREMENT
#include "stage_timing.hpp"
#define VF_STAGE_MARK(stage) do { if (trace) { trace->transition(benchmark::Stage::stage); } } while (false)
#else
#define VF_STAGE_MARK(stage) static_cast<void>(0)
#endif

namespace vectorforge {
namespace {

// Deliberately independent validation and execution: this path never calls the
// scalar oracle or shares predicate/scoring/candidate-collection helpers with it.
void validate_floats(std::span<const float> values) {
    for (const auto value : values) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("batched query inputs must be finite");
        }
    }
}

void validate_query_vector(const EmbeddingBuffer& embeddings, std::span<const float> query) {
    if (embeddings.dimension() == 0 || embeddings.dimension() != query.size()) {
        throw std::invalid_argument("query must match the positive embedding dimension");
    }
    validate_floats(query);
}

#if !defined(VECTORFORGE_STAGE_MEASUREMENT) && !defined(VECTORFORGE_PREDICATE_STUDY)
void validate_inputs(const ColumnBatch& columns, const EmbeddingBuffer& embeddings,
                     std::span<const RecordID> ids, std::span<const float> query,
                     std::span<const Predicate> predicates) {
    const auto rows = columns.row_count();
    if (rows != ids.size() || rows != embeddings.row_count()) {
        throw std::invalid_argument("features, embeddings and Record IDs must have equal row counts");
    }
    validate_query_vector(embeddings, query);
    for (std::size_t index = 0; index < columns.column_count(); ++index) {
        std::visit([rows](auto values) {
            if (values.size() != rows) {
                throw std::invalid_argument("numeric column length does not match row count");
            }
            if constexpr (std::same_as<typename decltype(values)::value_type, float>) {
                validate_floats(values);
            }
        }, columns.column_view(index));
    }
    detail::validate_predicates(columns, predicates);

    std::unordered_set<RecordID> seen;
    for (const auto id : ids) {
        if (!seen.insert(id).second) {
            throw std::invalid_argument("Record IDs must be unique");
        }
    }
    for (std::size_t row = 0; row < rows; ++row) {
        validate_floats(embeddings.row(row));
    }
}
#endif

template <typename Predicates>
std::vector<ScoredRecord> execute_query(
    const ColumnBatch& columns, const EmbeddingBuffer& embeddings,
    std::span<const RecordID> record_ids, std::span<const float> query,
    Predicates predicates, std::size_t k, std::size_t batch_size
#ifdef VECTORFORGE_STAGE_MEASUREMENT
    , benchmark::StageTrace* trace
#endif
) {
    std::vector<ScoredRecord> candidates;
    if (k == 0) {
        VF_STAGE_MARK(done);
        return candidates;
    }
    const auto better = [](const ScoredRecord& a, const ScoredRecord& b) {
        return a.score > b.score || (a.score == b.score && a.id < b.id);
    };
    std::array<std::size_t, detail::candidate_window_capacity> rows;
    std::array<float, detail::candidate_window_capacity> scores;
    std::size_t used = 0;
    auto flush = [&] {
        if (used == 0) { return; }
        VF_STAGE_MARK(scoring);
        const auto completed = detail::score_candidates(embeddings, query, std::span(rows).first(used),
                                                        std::span(scores).first(used));
        VF_STAGE_MARK(heap);
        for (std::size_t i = 0; i < completed; ++i) {
            const ScoredRecord candidate{record_ids[rows[i]], scores[i]};
            // With "better" as the heap comparator, the root is the worst
            // retained candidate. Never grow beyond K, even during replacement.
            if (candidates.size() < k) {
                candidates.push_back(candidate);
                std::push_heap(candidates.begin(), candidates.end(), better);
            } else if (better(candidate, candidates.front())) {
                std::pop_heap(candidates.begin(), candidates.end(), better);
                candidates.back() = candidate;
                std::push_heap(candidates.begin(), candidates.end(), better);
            }
        }
        if (completed != used) {
            throw std::overflow_error("batched dot product produced a non-finite score");
        }
        VF_STAGE_MARK(filtering);
        used = 0;
    };
    VF_STAGE_MARK(filtering);
    for (std::size_t offset = 0; offset < columns.row_count();) {
        const auto batch = make_batch(columns, embeddings, offset, batch_size);
        for (std::size_t local = 0; local < batch.row_count(); ++local) {
            if (!detail::matches_row(batch, local, predicates)) { continue; }
            rows[used++] = batch.global_row(local);
            if (used == rows.size()) { flush(); }
        }
        flush(); // Do not retain a partial window across batch boundaries.
        // make_batch bounds this sum by the dataset row count, even for SIZE_MAX
        // batch sizes. Advancing by batch_size instead could overflow or skip rows.
        offset += batch.row_count();
    }
    VF_STAGE_MARK(sorting);
    std::sort_heap(candidates.begin(), candidates.end(), better);
    VF_STAGE_MARK(done);
    return candidates;
}

} // namespace

#if !defined(VECTORFORGE_STAGE_MEASUREMENT) && !defined(VECTORFORGE_PREDICATE_STUDY)
std::vector<ScoredRecord> execute_batched(
    const ColumnBatch& columns, const EmbeddingBuffer& embeddings,
    std::span<const RecordID> record_ids, std::span<const float> query,
    std::span<const Predicate> predicates, std::size_t k, std::size_t batch_size) {
    if (batch_size == 0) {
        throw std::invalid_argument("batch size must be positive");
    }
    validate_inputs(columns, embeddings, record_ids, query, predicates);
    return execute_query(columns, embeddings, record_ids, query, predicates, k, batch_size);
}
#endif

#ifdef VECTORFORGE_STAGE_MEASUREMENT
std::vector<ScoredRecord> benchmark::execute_batched_stages(
    const ValidatedDataset& dataset, std::span<const float> query,
    std::span<const Predicate> predicates, std::size_t k, std::size_t batch_size, StageTrace* trace) {
    if (trace) { trace->start(); }
#elif defined(VECTORFORGE_PREDICATE_STUDY)
std::vector<ScoredRecord> benchmark::execute_legacy_predicates(
    const ValidatedDataset& dataset, std::span<const float> query,
    std::span<const Predicate> predicates, std::size_t k, std::size_t batch_size) {
#else
std::vector<ScoredRecord> execute_batched(
    const ValidatedDataset& dataset, std::span<const float> query,
    std::span<const Predicate> predicates, std::size_t k, std::size_t batch_size) {
#endif
    if (batch_size == 0) {
        throw std::invalid_argument("batch size must be positive");
    }
    const auto& columns = dataset.columns();
    const auto& embeddings = dataset.embeddings();
    validate_query_vector(embeddings, query);
    detail::validate_predicates(columns, predicates);
    const auto ids = dataset.record_ids();
    const auto scan = [&](auto filters) {
        return execute_query(columns, embeddings, ids, query, filters, k, batch_size
#ifdef VECTORFORGE_STAGE_MEASUREMENT
                             , trace
#endif
        );
    };
#ifndef VECTORFORGE_PREDICATE_STUDY
    if (k != 0 && !predicates.empty() && predicates.size() <= detail::bound_predicate_capacity &&
        columns.row_count() != 0) {
        detail::BoundStorage storage;
        return scan(detail::bind_validated(columns, predicates, storage));
    }
#endif
    return scan(predicates);
}

} // namespace vectorforge

#undef VF_STAGE_MARK
