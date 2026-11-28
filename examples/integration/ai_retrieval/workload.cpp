#include "query_batch.hpp"
#include "workload_fixture.hpp"

#include <vectorforge/batched_executor.hpp>
#include <vectorforge/column_batch.hpp>
#include <vectorforge/embedding_buffer.hpp>
#include <vectorforge/filtered_count.hpp>
#include <vectorforge/filtered_sum.hpp>
#include <vectorforge/query_types.hpp>
#include <vectorforge/scalar_reference.hpp>
#include <vectorforge/validated_dataset.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <charconv>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace {
using namespace vectorforge;
using namespace vectorforge::consumer::fixture;

constexpr std::size_t memory_budget = 512ULL * 1024 * 1024;

void preflight(const Cell& cell, bool report = true) {
    const auto embedding = cell.rows * dimension * sizeof(float);
    const auto numeric_ids = cell.rows * (3 * sizeof(std::int32_t) + sizeof(std::int64_t) + sizeof(RecordID));
    const auto oracle_metadata = cell.rows * sizeof(Metadata);
    const auto snapshot = embedding + numeric_ids;
    const auto oracle_candidates = cell.matches * sizeof(ScoredRecord);
    // ID-set allowance is a conservative policy estimate, NOT an allocator bound.
    const auto id_validation_allowance = cell.rows * 128;
    // Full-sort vector growth may hold old and new allocations at once.
    const auto reference_growth_allowance = 3 * oracle_candidates;
    const auto oracle_phase = embedding + oracle_metadata + oracle_candidates + cell.rows;
    const auto admission_phase = embedding + oracle_metadata + numeric_ids + snapshot + id_validation_allowance;
    const auto query_phase = snapshot + reference_growth_allowance;
    const auto runtime_allowance = std::size_t{64} * 1024 * 1024;
    const auto estimate = std::max({oracle_phase, admission_phase, query_phase}) + runtime_allowance;
    require(estimate <= memory_budget, "preflight estimate exceeds the 512 MiB budget");
    if (!report) { return; }
    std::cout << "preflight cell=" << cell.name << " embedding_bytes=" << embedding
              << " numeric_id_bytes=" << numeric_ids << " oracle_metadata_bytes=" << oracle_metadata
              << " snapshot_payload_bytes=" << snapshot << " oracle_candidates_bytes=" << oracle_candidates
              << " id_validation_allowance_bytes=" << id_validation_allowance
              << " full_sort_growth_allowance_bytes=" << reference_growth_allowance
              << " estimated_bytes=" << estimate << " budget_bytes=" << memory_budget
              << " estimate_is_not_peak_RSS=true\n" << std::flush;
}

void export_golden(const std::string& path, const Cell& cell, const Golden& golden) {
    require(!std::filesystem::exists(path), "refusing to overwrite correctness expectations");
    std::ofstream output(path);
    require(output.good(), "cannot create correctness expectations");
    output << "VF_EXPECTATIONS_1 " << cell.name << ' ' << cell.rows << ' ' << golden.expected.count << ' '
           << golden.expected.tokens << ' ' << golden.data_hash << ' ' << golden.query_hash << '\n';
    for (std::size_t q = 0; q < query_count; ++q) {
        output << q << ' ' << result_fingerprint(golden.expected.ranked[q]) << '\n';
        for (const auto& value : golden.expected.ranked[q]) {
            output << value.id << ' ' << std::bit_cast<std::uint32_t>(value.score) << '\n';
        }
    }
    output.close(); require(output.good(), "cannot finish correctness expectations");
}

void run(const Cell& cell, const std::string& export_path = {}) {
    preflight(cell);
    const NearestEnvironment environment;
    const auto queries = query_inputs();
    Fingerprint query_hash, data_hash;
    for (const auto& query : queries) { for (const auto value : query) { query_hash.add(std::bit_cast<std::uint32_t>(value)); } }
    Expected expected;
    std::optional<ValidatedDataset> snapshot;
    {
        auto logical = generate(cell);
        expected = independent_oracle(logical, queries, cell); // Never calls a VectorForge executor/reference.
        for (const auto& row : logical.rows) {
            data_hash.add(row.id); data_hash.add(static_cast<std::uint32_t>(row.tenant_id));
            data_hash.add(static_cast<std::uint32_t>(row.category_id)); data_hash.add(static_cast<std::uint64_t>(row.updated_at));
            data_hash.add(static_cast<std::uint32_t>(row.token_count));
        }
        for (const auto value : logical.embeddings) { data_hash.add(std::bit_cast<std::uint32_t>(value)); }
        const auto inputs = own_inputs(std::move(logical));
        snapshot.emplace(inputs.columns, inputs.embeddings, inputs.ids);
        require(snapshot->columns().row_count() == cell.rows && snapshot->embeddings().row_count() == cell.rows,
                "snapshot row alignment");
        require(snapshot->columns().column<std::int32_t>(tenant_column).data() != inputs.columns.column<std::int32_t>(tenant_column).data()
                && snapshot->embeddings().row(0).data() != inputs.embeddings.row(0).data()
                && snapshot->record_ids().data() != inputs.ids.data(), "snapshot ownership must be independent");
        for (std::size_t row = 0; row < cell.rows; ++row) {
            require(snapshot->record_ids()[row] == logical.rows[row].id, "snapshot ID mapping");
        }
    } // All original inputs and oracle-owned logical data are destroyed before any query.

    const auto count = count_where(*snapshot, predicates, batch_size);
    // Existing raw-column SUM, even though these columns belong to an admitted snapshot.
    const auto tokens = sum_where(snapshot->columns(), tokens_column, predicates, batch_size);
    require(count == expected.count && tokens == expected.tokens, "candidate COUNT/SUM mismatch");
    std::vector<ScoredRecord> retained;
    for (std::size_t q = 0; q < query_count; ++q) {
        auto bounded = execute_batched(*snapshot, queries[q], predicates, top_k, batch_size);
        const auto full_sort = execute_scalar_reference(*snapshot, queries[q], predicates, top_k);
        exact(bounded, expected.ranked[q]);
        exact(full_sort, expected.ranked[q]);
        exact(bounded, full_sort);
        if (q == 0) { retained = std::move(bounded); }
        std::cout << "cell=" << cell.name << " query=" << q << " exact_top_k=" << top_k << " three_way_agreement=true\n";
    }
    snapshot.reset();
    exact(retained, expected.ranked[0]);
    std::cout << "PASS cell=" << cell.name << " rows=" << cell.rows << " candidates=" << count << " token_sum=" << tokens
              << " queries=" << query_count << " top_k=" << top_k << " batch=" << batch_size
              << " tail_rows=" << cell.rows % batch_size << " seed=" << seed
              << " data_fingerprint=" << data_hash.value << " query_fingerprint=" << query_hash.value
              << " source_released_before_queries=true owned_result_survives_snapshot=true\n";
    if (!export_path.empty()) { export_golden(export_path, cell, Golden{expected, data_hash.value, query_hash.value}); }
    // The default path remains the complete, untimed correctness gate.
    // Ordinary finite grid inputs do not establish arbitrary libm-provider side-effect equivalence.
}

struct QueryObservation { Tick start = 0, end = 0; std::size_t capacity_bytes = 0; };
struct Session {
    Tick start = 0, end = 0;
    std::size_t count = 0;
    std::int64_t tokens = 0;
    std::array<Top, query_count> sink{};
    std::array<QueryObservation, query_count> query{};
};
struct Measurement {
    const Cell& cell;
    const Golden& golden;
    std::string_view mode, path, run_id;
};

void session(const ValidatedDataset& snapshot, const Queries& queries, bool bounded, Session& observation, bool timed) {
    if (timed) { observation.start = now_ns(); }
    observation.count = count_where(snapshot, predicates, batch_size);
    observation.tokens = sum_where(snapshot.columns(), tokens_column, predicates, batch_size);
    for (std::size_t q = 0; q < query_count; ++q) {
        if (timed) { observation.query[q].start = now_ns(); }
        {
            const auto result = bounded ? execute_batched(snapshot, queries[q], predicates, top_k, batch_size)
                                        : execute_scalar_reference(snapshot, queries[q], predicates, top_k);
            if (timed) { observation.query[q].end = now_ns(); }
            require(result.size() == top_k, "measurement result size changed");
            observation.query[q].capacity_bytes = result.capacity() * sizeof(ScoredRecord);
            std::copy(result.begin(), result.end(), observation.sink[q].begin());
        } // Result destruction and sink copy are inside the session, outside query-call timing.
    }
    if (timed) { observation.end = now_ns(); }
}
std::uint64_t session_fingerprint(const Session& observation) {
    Fingerprint hash; hash.add(observation.count); hash.add(static_cast<std::uint64_t>(observation.tokens));
    for (const auto& result : observation.sink) { hash.add(result_fingerprint(result)); }
    return hash.value;
}
void validate(const Session& observation, const Golden& golden) {
    require(observation.count == golden.expected.count && observation.tokens == golden.expected.tokens,
            "measurement COUNT/SUM differs from independent expectations");
    for (std::size_t q = 0; q < query_count; ++q) { exact(observation.sink[q], golden.expected.ranked[q]); }
}
void common(const Measurement& m, std::string_view record, std::uint64_t result_hash) {
    std::cout << "{\"record\":\"" << record << "\",\"mode\":\"" << m.mode << "\",\"cell\":\"" << m.cell.name
              << "\",\"path\":\"" << m.path << "\",\"run_id\":\"" << m.run_id << "\",\"n\":" << m.cell.rows
              << ",\"m\":" << m.cell.matches << ",\"d\":" << dimension << ",\"k\":" << top_k << ",\"batch\":" << batch_size
              << ",\"scored_record_bytes\":" << sizeof(ScoredRecord) << ",\"count\":" << m.golden.expected.count
              << ",\"token_sum\":" << m.golden.expected.tokens << ",\"data_fp\":" << m.golden.data_hash
              << ",\"query_fp\":" << m.golden.query_hash << ",\"result_fp\":" << result_hash;
}
void interval(const Measurement& m, std::string_view record, std::string_view stage, Tick start, Tick end, std::uint64_t hash) {
    require(end >= start, "non-monotonic measurement interval");
    common(m, record, hash);
    std::cout << ",\"stage\":\"" << stage << "\",\"start_ns\":" << start << ",\"end_ns\":" << end
              << ",\"duration_ns\":" << end - start << "}\n";
}
void emit_session(const Measurement& m, const Session& observation, std::string_view period, std::size_t index) {
    common(m, "session", session_fingerprint(observation));
    std::cout << ",\"period\":\"" << period << "\",\"session\":" << index << ",\"start_ns\":" << observation.start
              << ",\"end_ns\":" << observation.end << ",\"duration_ns\":" << observation.end - observation.start << "}\n";
    for (std::size_t q = 0; q < query_count; ++q) {
        common(m, "query", result_fingerprint(observation.sink[q]));
        std::cout << ",\"period\":\"" << period << "\",\"session\":" << index << ",\"query\":" << q
                  << ",\"start_ns\":" << observation.query[q].start << ",\"end_ns\":" << observation.query[q].end
                  << ",\"duration_ns\":" << observation.query[q].end - observation.query[q].start
                  << ",\"result_capacity_bytes\":" << observation.query[q].capacity_bytes << "}\n";
    }
}

void profile(const Measurement& m, const Queries& queries, std::size_t fixed_calls) {
    constexpr std::size_t maximum_calls = 32'768;
    constexpr Tick target_ns = 2'500'000'000;
    require(m.cell.rows == 100'000, "profiling is restricted to the two N100K cells");
    require(fixed_calls <= maximum_calls && fixed_calls % query_count == 0,
            "profile calls must be a bounded multiple of eight");
    // Copy only the twenty owning records, never retain full-sort vector capacity.
    // At most 10 MiB of result payload; every call is checked after the hot loop.
    std::vector<Top> results(fixed_calls == 0 ? maximum_calls : fixed_calls);
    std::optional<Inputs> source; source.emplace(construct_inputs(m.cell));
    require(input_fingerprint(*source) == m.golden.data_hash, "profile dataset fingerprint changed");
    ValidatedDataset snapshot(source->columns, source->embeddings, source->ids);
    source.reset();
    const bool bounded = m.path == "bounded";
    require(count_where(snapshot, predicates, batch_size) == m.golden.expected.count &&
            sum_where(snapshot.columns(), tokens_column, predicates, batch_size) == m.golden.expected.tokens,
            "profile COUNT/SUM differs from independent expectations");
    for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t q = 0; q < query_count; ++q) {
            const auto result = bounded ? execute_batched(snapshot, queries[q], predicates, top_k, batch_size)
                                        : execute_scalar_reference(snapshot, queries[q], predicates, top_k);
            exact(result, m.golden.expected.ranked[q]);
        }
    }
    std::size_t calls = 0;
    const auto start = now_ns();
    do {
        require(calls + query_count <= results.size(), "profile result-storage limit reached");
        for (std::size_t q = 0; q < query_count; ++q) {
            const auto result = bounded ? execute_batched(snapshot, queries[q], predicates, top_k, batch_size)
                                        : execute_scalar_reference(snapshot, queries[q], predicates, top_k);
            require(result.size() == top_k, "profile result size changed");
            std::copy(result.begin(), result.end(), results[calls++].begin());
        } // Result copy/destruction and one clock check per eight calls are included.
        require(now_ns() - start < 8'000'000'000, "profile interval exceeded its time budget");
    } while (fixed_calls != 0 ? calls < fixed_calls : now_ns() - start < target_ns);
    const auto end = now_ns();
    Fingerprint hash;
    for (std::size_t i = 0; i < calls; ++i) {
        exact(results[i], m.golden.expected.ranked[i % query_count]);
        hash.add(result_fingerprint(results[i]));
    }
    common(m, "profile", hash.value);
    std::cout << ",\"start_ns\":" << start << ",\"end_ns\":" << end << ",\"duration_ns\":" << end - start
              << ",\"calls\":" << calls << ",\"fixed_calls\":" << fixed_calls
              << ",\"all_results_exact\":true,\"source_released\":true,\"count_sum_outside_interval\":true}\n";
}

void timing(const Measurement& m, const Queries& queries) {
    // All logs/results have fixed small storage allocated BEFORE the continuous B..session10 window.
    std::array<Session, 10> initial{}, steady{};
    std::array<Session, 2> warmup{};
    std::optional<Inputs> source;
    std::optional<ValidatedDataset> snapshot;
    const auto a0 = now_ns(); source.emplace(construct_inputs(m.cell)); const auto a1 = now_ns();
    // Input binding scans are outside construction and continuous admission/session timing.
    require(input_fingerprint(*source) == m.golden.data_hash, "measurement dataset fingerprint changed");
    const auto b0 = now_ns(); snapshot.emplace(source->columns, source->embeddings, source->ids); const auto b1 = now_ns();
    const auto c0 = now_ns(); source.reset(); const auto c1 = now_ns();
    for (auto& observation : initial) { session(*snapshot, queries, m.path == "bounded", observation, true); }
    // No oracle evaluation, output, fingerprinting or expected-result comparisons above.
    for (const auto& observation : initial) { validate(observation, m.golden); }
    for (auto& observation : warmup) {
        session(*snapshot, queries, m.path == "bounded", observation, false); validate(observation, m.golden);
    }
    for (auto& observation : steady) {
        session(*snapshot, queries, m.path == "bounded", observation, true); validate(observation, m.golden);
    }
    const auto e0 = now_ns(); snapshot.reset(); const auto e1 = now_ns();
    const auto hash = session_fingerprint(initial.front());
    interval(m, "phase", "construction", a0, a1, hash);
    interval(m, "phase", "admission", b0, b1, hash);
    interval(m, "phase", "source_release", c0, c1, hash);
    for (std::size_t i = 0; i < initial.size(); ++i) {
        emit_session(m, initial[i], "initial", i);
        if (i == 0 || i == 9) { interval(m, "prefix", i == 0 ? "one_session" : "ten_sessions", b0, initial[i].end, hash); }
    }
    common(m, "warmup", hash); std::cout << ",\"sessions\":2}\n";
    for (std::size_t i = 0; i < steady.size(); ++i) { emit_session(m, steady[i], "steady", i); }
    interval(m, "phase", "snapshot_release", e0, e1, hash);
    common(m, "complete", hash); std::cout << ",\"sessions\":22,\"steady_sessions\":10,\"queries\":176}\n";
}

void checkpoint(const Measurement& m, std::string_view stage, std::uint64_t hash) {
    std::ifstream status("/proc/self/status");
    require(status.good(), "memory mode requires Linux /proc/self/status");
    std::string line;
    std::uint64_t rss = 0, hwm = 0;
    while (std::getline(status, line)) {
        if (line.starts_with("VmRSS:")) { rss = std::stoull(line.substr(6)) * 1024; }
        if (line.starts_with("VmHWM:")) { hwm = std::stoull(line.substr(6)) * 1024; }
    }
    require(rss > 0 && hwm > 0, "missing process RSS counters");
    common(m, "checkpoint", hash);
    std::cout << ",\"stage\":\"" << stage << "\",\"timestamp_ns\":" << now_ns()
              << ",\"rss_bytes\":" << rss << ",\"os_hwm_bytes\":" << hwm << "}\n" << std::flush;
}
void memory(const Measurement& m, const Queries& queries) {
    Session observation{};
    // Small expected-output storage is included in the baseline; no oracle dataset or scores exist here.
    observation.count = m.golden.expected.count; observation.tokens = m.golden.expected.tokens;
    observation.sink = m.golden.expected.ranked;
    const auto hash = session_fingerprint(observation);
    checkpoint(m, "before_construction", hash);
    std::optional<Inputs> source; source.emplace(construct_inputs(m.cell));
    checkpoint(m, "after_construction", hash);
    require(input_fingerprint(*source) == m.golden.data_hash, "memory dataset fingerprint changed");
    std::optional<ValidatedDataset> snapshot; snapshot.emplace(source->columns, source->embeddings, source->ids);
    checkpoint(m, "after_admission", hash);
    source.reset(); checkpoint(m, "after_source_release", hash);
    for (std::size_t i = 0; i < 10; ++i) {
        session(*snapshot, queries, m.path == "bounded", observation, false); validate(observation, m.golden);
    }
    checkpoint(m, "after_sessions", session_fingerprint(observation));
    snapshot.reset(); checkpoint(m, "after_snapshot_release", hash);
    common(m, "complete", hash);
    std::cout << ",\"sessions\":10,\"queries\":80,\"allocation_calls\":null,\"allocation_scope\":\"unavailable_without_global_allocator_override\",\"result_capacities_bytes\":[";
    for (std::size_t q = 0; q < query_count; ++q) { if (q != 0) { std::cout << ','; } std::cout << observation.query[q].capacity_bytes; }
    std::cout << "]}\n";
}

using vectorforge::consumer::SchedulingPolicy;

constexpr std::array policy_names{
    std::pair{"s0", SchedulingPolicy::contiguous},
    std::pair{"s1", SchedulingPolicy::round_robin},
    std::pair{"s2", SchedulingPolicy::dynamic},
};

std::string_view policy_name(SchedulingPolicy policy) {
    for (const auto& [name, candidate] : policy_names) {
        if (policy == candidate) { return name; }
    }
    throw std::invalid_argument("unknown worker scheduling policy");
}

struct BatchMode {
    std::string name;
    std::optional<std::size_t> workers;
    SchedulingPolicy policy = SchedulingPolicy::contiguous;
};
struct BatchBenchmark {
    std::vector<std::size_t> worker_budgets;
    std::vector<SchedulingPolicy> policies{SchedulingPolicy::contiguous};
    std::size_t warmup = 2, iterations = 12;
    std::size_t requests = query_count;
    std::string_view order;
    bool mixed = false;
};

BatchBenchmark batch_options(std::span<char*> args) {
    BatchBenchmark options;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string_view option = args[i];
        if (option == "--mixed") { options.mixed = true; continue; }
        require(option == "--workers" || option == "--warmup" || option == "--iterations" ||
                option == "--policy" || option == "--order" || option == "--requests", "unknown query batch option");
        require(++i < args.size(), "missing query batch option value");
        const std::string_view value = args[i];
        if (option == "--order") {
            require(value == "light-first" || value == "heavy-first" || value == "alternating" || value == "shuffled",
                    "unknown mixed workload order");
            options.order = value;
            continue;
        }
        if (option == "--policy") {
            const auto entry = std::ranges::find_if(policy_names, [&](const auto& item) { return item.first == value; });
            require(entry != policy_names.end(), "worker policy must be s0, s1 or s2");
            if (entry->second != SchedulingPolicy::contiguous) {
                require(std::ranges::find(options.policies, entry->second) == options.policies.end(), "duplicate worker policy");
                options.policies.push_back(entry->second);
            }
            continue;
        }
        std::size_t number = 0;
        const auto parsed = std::from_chars(value.data(), value.data() + value.size(), number);
        require(parsed.ec == std::errc{} && parsed.ptr == value.data() + value.size(), "invalid query batch option value");
        if (option == "--workers") {
            require(number > 0, "worker budget must be positive");
            require(std::ranges::find(options.worker_budgets, number) == options.worker_budgets.end(), "duplicate worker budget");
            options.worker_budgets.push_back(number);
        } else if (option == "--warmup") {
            require(number <= 20, "warmup must be at most 20 rounds");
            options.warmup = number;
        } else if (option == "--requests") {
            require(number == query_count || number == 32, "requests must be 8 or 32");
            options.requests = number;
        } else {
            require(number > 0 && number <= 100, "iterations must be between 1 and 100");
            options.iterations = number;
        }
    }
    require(options.mixed || options.order.empty(), "--order requires --mixed");
    if (options.order.empty()) { options.order = options.mixed ? "light-first" : "original"; }
    return options;
}

std::vector<std::size_t> request_order(const BatchBenchmark& options) {
    std::vector<std::size_t> order(options.requests);
    std::iota(order.begin(), order.end(), std::size_t{0});
    const auto half = order.size() / 2;
    if (options.order == "heavy-first") {
        std::rotate(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(half), order.end());
    } else if (options.order == "alternating") {
        for (std::size_t i = 0; i < half; ++i) {
            order[2 * i] = i;
            order[2 * i + 1] = i + half;
        }
    } else if (options.order == "shuffled") {
        Random random(seed + 3);
        for (auto remaining = order.size(); remaining > 1; --remaining) {
            std::swap(order[remaining - 1], order[random.index(remaining)]);
        }
    }
    return order;
}

void emit_numbers(const auto& values) {
    const char* separator = "";
    std::cout << '[';
    for (const auto number : values) {
        std::cout << separator << number;
        separator = ",";
    }
    std::cout << ']';
}

struct BatchQuerySample {
    Tick assignment_ns, service_ns, completion_ns;
};
struct BatchSample {
    std::size_t mode, round, effective, started, result_capacity_bytes;
    Tick duration_ns;
    std::vector<BatchQuerySample> queries;
};
struct BatchDiagnostic {
    std::size_t peak;
    std::vector<std::size_t> worker_by_request;
    std::vector<Tick> service_by_worker;
};

void query_batch_benchmark(const Cell& cell, const BatchBenchmark& options) {
    using namespace vectorforge::consumer;
    const auto complete_start = now_ns();
    const auto max_matches = options.mixed ? cell.rows : cell.matches;
    preflight({cell.name, cell.rows, max_matches}, false);
    require(std::fesetenv(FE_DFL_ENV) == 0 && std::fegetround() == FE_TONEAREST, "benchmark needs default nearest FP environment");
    std::vector<BatchMode> modes{{"serial_a", std::nullopt}, {"serial_b", std::nullopt}};
    for (const auto budget : options.worker_budgets) {
        for (const auto policy : options.policies) {
            const auto suffix = "workers_" + std::to_string(budget);
            modes.push_back({policy == SchedulingPolicy::contiguous ? suffix : std::string(policy_name(policy)) + "_" + suffix,
                             budget, policy});
        }
    }
    const auto prep_start = now_ns();
    std::vector<Query> queries(options.requests);
    fill_queries(queries);
    const auto order = request_order(options);
    std::vector<QueryRequest> requests;
    requests.reserve(options.requests);
    for (const auto original : order) {
        std::vector<Predicate> filters;
        if (!options.mixed || original < options.requests / 2) { filters.assign(predicates.begin(), predicates.end()); }
        requests.push_back({{queries[original].begin(), queries[original].end()}, std::move(filters), top_k, batch_size});
    }
    const auto preparation_ns = now_ns() - prep_start;

    std::vector<Top> expected(options.requests);
    std::shared_ptr<const ValidatedDataset> snapshot;
    std::uint64_t data_hash = 0;
    Tick construction_ns = 0, admission_ns = 0, verification_ns = 0;
    {
        const auto start = now_ns();
        auto logical = generate(cell);
        const auto generated = now_ns();
        for (std::size_t i = 0; i < requests.size(); ++i) {
            const auto matches = requests[i].predicates.empty() ? cell.rows : cell.matches;
            expected[order[i]] = independent_top(logical, queries[order[i]], requests[i].predicates, matches);
        }
        const auto oracle_done = now_ns();
        const auto source = own_inputs(std::move(logical));
        const auto converted = now_ns();
        data_hash = input_fingerprint(source);
        const auto admission_start = now_ns();
        snapshot = std::make_shared<const ValidatedDataset>(source.columns, source.embeddings, source.ids);
        admission_ns = now_ns() - admission_start;
        construction_ns = (generated - start) + (converted - oracle_done);
        verification_ns = (oracle_done - generated) + (admission_start - converted);
    }
    const auto reference_start = now_ns();
    Fingerprint result_hash;
    for (std::size_t i = 0; i < requests.size(); ++i) {
        exact(execute_scalar_reference(*snapshot, requests[i].query, requests[i].predicates, requests[i].k), expected[order[i]]);
    }
    for (const auto& records : expected) { result_hash.add(result_fingerprint(records)); }
    verification_ns += now_ns() - reference_start;

    std::vector<BatchSample> samples;
    std::vector<BatchDiagnostic> diagnostics;
    samples.reserve(modes.size() * options.iterations);
    diagnostics.reserve(modes.size());
    const auto ns = [](auto duration) { return std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count(); };
    {
        const QueryBatch batch(std::move(snapshot), std::move(requests));
        const auto verify = [&](const BatchResult& result) {
            std::size_t capacity_bytes = 0;
            require(result.queries.size() == expected.size(), "query batch size mismatch");
            for (std::size_t i = 0; i < expected.size(); ++i) {
                const auto& outcome = result.queries[i].outcome;
                if (const auto* error = std::get_if<std::exception_ptr>(&outcome)) { std::rethrow_exception(*error); }
                const auto& records = std::get<QueryRecords>(outcome);
                exact(records, expected[order[i]]);
                capacity_bytes += records.capacity() * sizeof(ScoredRecord);
            }
            return capacity_bytes;
        };
        for (std::size_t round = 0; round < options.warmup + options.iterations; ++round) {
            for (std::size_t position = 0; position < modes.size(); ++position) {
                const auto rotated = round % 2 == 0 ? position : modes.size() - 1 - position;
                const auto mode = (round / 2 + rotated) % modes.size();
                const auto submitted = QueryClock::now();
                const auto result = batch.execute(modes[mode].workers, false, modes[mode].policy);
                const auto finished = QueryClock::now();
                const auto verify_start = now_ns();
                const auto capacity_bytes = verify(result);
                verification_ns += now_ns() - verify_start;
                if (round < options.warmup) { continue; }

                BatchSample sample{mode, round - options.warmup, result.effective_workers, result.started_workers,
                                   capacity_bytes, ns(finished - submitted), {}};
                sample.queries.reserve(result.queries.size());
                for (std::size_t i = 0; i < result.queries.size(); ++i) {
                    const auto& slot = result.queries[i];
                    sample.queries.push_back({ns(slot.started - submitted), ns(slot.finished - slot.started), ns(slot.finished - submitted)});
                }
                samples.push_back(std::move(sample));
            }
        }
        for (const auto& mode : modes) {
            auto result = batch.execute(mode.workers, true, mode.policy);
            require(result.observed_peak_queries && *result.observed_peak_queries >= 1 &&
                    *result.observed_peak_queries <= result.effective_workers, "query budget violated");
            const auto verify_start = now_ns();
            (void)verify(result);
            verification_ns += now_ns() - verify_start;
            require(result.observed_worker_by_request.size() == result.queries.size(), "missing worker assignments");
            std::vector<Tick> service(result.effective_workers);
            for (std::size_t i = 0; i < result.queries.size(); ++i) {
                const auto& slot = result.queries[i];
                service.at(result.observed_worker_by_request[i]) += ns(slot.finished - slot.started);
            }
            diagnostics.push_back({*result.observed_peak_queries, std::move(result.observed_worker_by_request), std::move(service)});
        }
    }
    const auto complete_ns = now_ns() - complete_start;
    std::cout << "{\"record\":\"batch_config\",\"cell\":\"" << cell.name << "\",\"mixed\":" << (options.mixed ? "true" : "false")
              << ",\"seed\":" << seed << ",\"n\":" << cell.rows << ",\"m_filtered\":" << cell.matches << ",\"d\":" << dimension
              << ",\"k\":" << top_k << ",\"batch\":" << batch_size << ",\"requests\":" << options.requests
              << ",\"warmup_rounds\":" << options.warmup << ",\"measured_rounds\":" << options.iterations
              << ",\"data_fp\":" << data_hash << ",\"query_fp\":" << query_fingerprint(queries) << ",\"result_fp\":" << result_hash.value
              << ",\"fp_environment\":\"FE_DFL_ENV / FE_TONEAREST\",\"instrumented_timing\":false,\"worker_budgets\":";
    emit_numbers(options.worker_budgets);
    std::cout << ",\"workload_order\":\"" << options.order << "\",\"request_order\":";
    emit_numbers(order);
    std::cout << ",\"policies\":[";
    const char* separator = "";
    for (const auto policy : options.policies) {
        std::cout << separator << '"' << policy_name(policy) << '"';
        separator = ",";
    }
    std::cout << "]}\n";
    std::cout << "{\"record\":\"batch_phases\",\"construction_ns\":" << construction_ns << ",\"admission_ns\":" << admission_ns
              << ",\"preparation_ns\":" << preparation_ns << ",\"verification_ns\":" << verification_ns
              << ",\"complete_ns\":" << complete_ns << "}\n";
    for (const auto& sample : samples) {
        const auto& mode = modes[sample.mode];
        std::cout << "{\"record\":\"batch_sample\",\"mode\":\"" << mode.name << "\",\"round\":" << sample.round
                  << ",\"policy\":\"" << (mode.workers ? policy_name(mode.policy) : "serial") << '"'
                  << ",\"request_count\":" << options.requests << ",\"requested_workers\":" << mode.workers.value_or(1)
                  << ",\"effective_workers\":" << sample.effective << ",\"started_workers\":" << sample.started
                  << ",\"duration_ns\":" << sample.duration_ns << ",\"result_capacity_bytes\":" << sample.result_capacity_bytes
                  << ",\"queries\":[";
        for (std::size_t i = 0; i < sample.queries.size(); ++i) {
            if (i != 0) { std::cout << ','; }
            const auto& query = sample.queries[i];
            std::cout << "{\"index\":" << i << ",\"request_id\":" << order[i]
                      << ",\"assignment_ns\":" << query.assignment_ns << ",\"service_ns\":" << query.service_ns
                      << ",\"completion_ns\":" << query.completion_ns << '}';
        }
        std::cout << "]}\n";
    }
    for (std::size_t i = 0; i < modes.size(); ++i) {
        const auto& mode = modes[i];
        const auto& diagnostic = diagnostics[i];
        std::cout << "{\"record\":\"batch_diagnostic\",\"mode\":\"" << mode.name << "\",\"policy\":\""
                  << (mode.workers ? policy_name(mode.policy) : "serial")
                  << "\",\"observed_peak_queries\":" << diagnostic.peak << ",\"worker_by_request\":";
        emit_numbers(diagnostic.worker_by_request);
        std::cout << ",\"worker_service_ns\":";
        emit_numbers(diagnostic.service_by_worker);
        std::cout << "}\n";
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        require(argc >= 2, "usage: workload CELL [--query-batch [--workers N]... [--policy s0|s1|s2]... [--requests 8|32] [--mixed [--order ORDER]] [--warmup N] [--iterations N] | --export FILE | --mode timing|memory|profile --path bounded|full-sort --run-id ID --expectations FILE [--calls N (profile only)]]");
        const auto cell = std::find_if(cells.begin(), cells.end(), [&](const auto& value) { return value.name == argv[1]; });
        if (cell == cells.end()) { throw std::invalid_argument("unknown workload cell"); }
        if (argc == 2) { run(*cell); return 0; }
        if (std::string_view(argv[2]) == "--query-batch") {
            query_batch_benchmark(*cell, batch_options({argv + 3, static_cast<std::size_t>(argc - 3)}));
            return 0;
        }
        if (argc == 4 && std::string_view(argv[2]) == "--export") { run(*cell, argv[3]); return 0; }
        require((argc == 10 || argc == 12) && std::string_view(argv[2]) == "--mode" && std::string_view(argv[4]) == "--path" &&
                std::string_view(argv[6]) == "--run-id" && std::string_view(argv[8]) == "--expectations", "invalid measurement arguments");
        const std::string_view mode = argv[3], path = argv[5], run_id = argv[7];
        require((mode == "timing" || mode == "memory" || mode == "profile") &&
                (path == "bounded" || path == "full-sort"), "invalid measurement mode/path");
        std::size_t fixed_calls = 0;
        if (argc == 12) {
            require(mode == "profile" && std::string_view(argv[10]) == "--calls", "invalid profile call limit");
            const std::string_view text = argv[11];
            const auto parsed = std::from_chars(text.data(), text.data() + text.size(), fixed_calls);
            require(parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() && fixed_calls > 0,
                    "invalid profile call count");
        }
        require(!run_id.empty() && run_id.size() <= 80 && std::all_of(run_id.begin(), run_id.end(), [](char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_';
        }), "invalid run ID");
        const auto golden = read_golden(argv[9], *cell);
        const auto queries = query_inputs();
        require(query_fingerprint(queries) == golden.query_hash, "measurement query fingerprint changed");
        const NearestEnvironment environment;
        const Measurement measurement{*cell, golden, mode, path, run_id};
        if (mode == "profile") { profile(measurement, queries, fixed_calls); }
        else if (mode == "timing") { timing(measurement, queries); } else { memory(measurement, queries); }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Workload exactness gate failed: " << error.what() << '\n'; return 1;
    }
}
