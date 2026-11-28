#include "workload_fixture.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <limits>
#include <utility>

namespace vectorforge::consumer::fixture {

LogicalData generate(const Cell& cell) {
    Random embeddings(seed), selection(seed + 1);
    std::vector<unsigned char> mask(cell.rows, 0);
    std::fill_n(mask.begin(), cell.matches, static_cast<unsigned char>(1));
    for (std::size_t remaining = cell.rows; remaining > 1; --remaining) {
        std::swap(mask[remaining - 1], mask[selection.index(remaining)]);
    }
    LogicalData data{std::vector<Metadata>(cell.rows), std::vector<float>(cell.rows * dimension)};
    std::size_t failed = 0;
    for (std::size_t row = 0; row < cell.rows; ++row) {
        auto& metadata = data.rows[row];
        metadata = {RecordID{1'000'003} + RecordID{2} * static_cast<RecordID>(row),
                    cutoff + 1 + static_cast<std::int64_t>(row % 1000), tenant, category,
                    1 + static_cast<std::int32_t>(row % 2048)};
        if (mask[row] == 0) {
            switch (failed++ % 3) {
            case 0: metadata.tenant_id = 9; break;
            case 1: metadata.category_id = 3; break;
            case 2: metadata.updated_at = cutoff - 1 - static_cast<std::int64_t>(row % 1000); break;
            }
        }
        for (std::size_t feature = 0; feature < dimension; ++feature) {
            data.embeddings[row * dimension + feature] = embeddings.grid();
        }
    }
    return data;
}

void fill_queries(std::span<Query> queries) {
    Random random(seed + 2);
    for (std::size_t i = 0; i < queries.size(); ++i) {
        for (auto& value : queries[i]) { value = random.grid(); }
        for (std::size_t previous = 0; previous < i; ++previous) {
            require(queries[i] != queries[previous], "query vectors must be distinct");
        }
    }
}

Queries query_inputs() {
    Queries queries;
    fill_queries(queries);
    return queries;
}

NumericConstant field(const Metadata& row, std::size_t column) {
    switch (column) {
    case tenant_column: return row.tenant_id;
    case category_column: return row.category_id;
    case updated_column: return row.updated_at;
    case tokens_column: return row.token_count;
    default: throw std::out_of_range("oracle metadata column");
    }
}

bool matches(const Metadata& row, std::span<const Predicate> filters) {
    for (const auto& predicate : filters) {
        const auto value = field(row, predicate.column_index);
        const auto match = std::visit([&]<typename T>(T constant) {
            const auto* typed = std::get_if<T>(&value);
            if (!typed) { throw std::invalid_argument("oracle predicate type"); }
            return compare(*typed, constant, predicate.comparison);
        }, predicate.constant);
        if (!match) { return false; }
    }
    return true;
}

Top independent_top(const LogicalData& data, const Query& query, std::span<const Predicate> filters,
                    std::size_t match_count) {
    std::vector<ScoredRecord> candidates;
    candidates.reserve(match_count);
    for (std::size_t row = 0; row < data.rows.size(); ++row) {
        if (!matches(data.rows[row], filters)) { continue; }
        float score = 0.0F;
        for (std::size_t feature = 0; feature < dimension; ++feature) {
            score = std::fma(query[feature], data.embeddings[row * dimension + feature], score);
            if (!std::isfinite(score)) { throw std::overflow_error("oracle nonfinite FMA prefix"); }
        }
        candidates.push_back({data.rows[row].id, score});
    }
    std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
        return a.score > b.score || (a.score == b.score && a.id < b.id);
    });
    require(candidates.size() == match_count && candidates.size() >= top_k, "oracle candidate enumeration");
    Top top;
    std::copy_n(candidates.begin(), top_k, top.begin());
    return top;
}

Expected independent_oracle(const LogicalData& data, const Queries& queries, const Cell& cell) {
    Expected expected;
    for (const auto& row : data.rows) {
        if (!matches(row)) { continue; }
        ++expected.count;
        const auto delta = static_cast<std::int64_t>(row.token_count);
        if ((delta > 0 && expected.tokens > std::numeric_limits<std::int64_t>::max() - delta) ||
            (delta < 0 && expected.tokens < std::numeric_limits<std::int64_t>::min() - delta)) {
            throw std::overflow_error("oracle token prefix overflow");
        }
        expected.tokens += delta;
    }
    require(expected.count == cell.matches, "actual candidate count differs from cell specification");
    for (std::size_t q = 0; q < queries.size(); ++q) {
        expected.ranked[q] = independent_top(data, queries[q], predicates, expected.count);
    }
    return expected;
}

void exact(std::span<const ScoredRecord> actual, std::span<const ScoredRecord> expected) {
    require(actual.size() == expected.size(), "Top-K result count mismatch");
    for (std::size_t i = 0; i < actual.size(); ++i) {
        require(actual[i].id == expected[i].id, "Top-K RecordID/order mismatch");
        require(std::bit_cast<std::uint32_t>(actual[i].score) == std::bit_cast<std::uint32_t>(expected[i].score),
                "Top-K score bit mismatch");
    }
}

Inputs own_inputs(LogicalData&& logical) {
    const auto rows = logical.rows.size();
    std::vector<std::int32_t> tenants, categories, tokens;
    std::vector<std::int64_t> timestamps;
    std::vector<RecordID> ids;
    tenants.reserve(rows); categories.reserve(rows); tokens.reserve(rows); timestamps.reserve(rows); ids.reserve(rows);
    for (const auto& row : logical.rows) {
        tenants.push_back(row.tenant_id); categories.push_back(row.category_id);
        timestamps.push_back(row.updated_at); tokens.push_back(row.token_count); ids.push_back(row.id);
    }
    std::vector<ColumnBatch::Column> columns;
    columns.emplace_back(std::move(tenants)); columns.emplace_back(std::move(categories));
    columns.emplace_back(std::move(timestamps)); columns.emplace_back(std::move(tokens));
    return {ColumnBatch(std::move(columns)), EmbeddingBuffer(rows, dimension, std::move(logical.embeddings)), std::move(ids)};
}
Inputs construct_inputs(const Cell& cell) { return own_inputs(generate(cell)); }

std::uint64_t query_fingerprint(std::span<const Query> queries) {
    Fingerprint hash;
    for (const auto& query : queries) { for (const auto value : query) { hash.add(std::bit_cast<std::uint32_t>(value)); } }
    return hash.value;
}
std::uint64_t result_fingerprint(std::span<const ScoredRecord> results) {
    Fingerprint hash;
    hash.add(results.size());
    for (const auto& value : results) { hash.add(value.id); hash.add(std::bit_cast<std::uint32_t>(value.score)); }
    return hash.value;
}
std::uint64_t input_fingerprint(const Inputs& inputs) {
    Fingerprint hash;
    const auto tenants = inputs.columns.column<std::int32_t>(tenant_column);
    const auto categories = inputs.columns.column<std::int32_t>(category_column);
    const auto timestamps = inputs.columns.column<std::int64_t>(updated_column);
    const auto tokens = inputs.columns.column<std::int32_t>(tokens_column);
    for (std::size_t row = 0; row < inputs.ids.size(); ++row) {
        hash.add(inputs.ids[row]); hash.add(static_cast<std::uint32_t>(tenants[row]));
        hash.add(static_cast<std::uint32_t>(categories[row])); hash.add(static_cast<std::uint64_t>(timestamps[row]));
        hash.add(static_cast<std::uint32_t>(tokens[row]));
    }
    for (std::size_t row = 0; row < inputs.ids.size(); ++row) {
        for (const auto value : inputs.embeddings.row(row)) { hash.add(std::bit_cast<std::uint32_t>(value)); }
    }
    return hash.value;
}

Golden read_golden(const std::string& path, const Cell& cell) {
    std::ifstream input(path);
    std::string version, name;
    std::size_t rows = 0;
    Golden golden;
    input >> version >> name >> rows >> golden.expected.count >> golden.expected.tokens >> golden.data_hash >> golden.query_hash;
    require(input.good() && version == "VF_EXPECTATIONS_1" && name == cell.name && rows == cell.rows &&
            golden.expected.count == cell.matches, "invalid correctness expectations header");
    for (std::size_t q = 0; q < query_count; ++q) {
        std::size_t index = query_count; std::uint64_t hash = 0;
        input >> index >> hash;
        require(input.good() && index == q, "invalid expected query ordering");
        for (auto& value : golden.expected.ranked[q]) {
            std::uint32_t bits = 0; input >> value.id >> bits; value.score = std::bit_cast<float>(bits);
            require(input.good() && std::isfinite(value.score), "invalid expected score");
        }
        require(hash == result_fingerprint(golden.expected.ranked[q]), "corrupt expected result fingerprint");
    }
    input >> std::ws; require(input.eof(), "unexpected trailing expectation data");
    return golden;
}

} // namespace vectorforge::consumer::fixture
