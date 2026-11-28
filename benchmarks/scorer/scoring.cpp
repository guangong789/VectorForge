#include "scoring.hpp"

#include <array>
#include <cerrno>
#include <cfenv>
#include <stdexcept>

namespace vectorforge::detail {
std::size_t score_candidates_native_scalar(const EmbeddingBuffer&, std::span<const float>,
                                           std::span<const std::size_t>, std::span<float>);
}

namespace vectorforge::benchmark::scorer {
namespace {

std::size_t score_groups(const EmbeddingBuffer& embeddings, std::span<const float> query,
                         std::span<const std::size_t> rows, std::span<float> output, std::span<const float> packed) {
    const auto group_size = query.size() * lanes;
    std::size_t first = 0;
    for (; rows.size() - first >= lanes; first += lanes) {
        const auto saved_errno = errno;
        std::fenv_t checkpoint;
        // As with the existing gather experiment, only run this on the guarded
        // platform, where a valid checkpoint can be restored without failure.
        if (std::fegetenv(&checkpoint) != 0) {
            errno = saved_errno;
            break;
        }
        const auto group = packed.subspan(first * query.size(), group_size);
        if (!score_packed_eight(query, group, output.subspan(first, lanes))) {
            if (std::fesetenv(&checkpoint) != 0) {
                throw std::runtime_error("cannot restore packed-scorer FP checkpoint");
            }
            errno = saved_errno;
            return first + detail::score_candidates_scalar(embeddings, query, rows.subspan(first, lanes),
                                                           output.subspan(first, lanes));
        }
    }
    return first + detail::score_candidates_scalar(embeddings, query, rows.subspan(first), output.subspan(first));
}

} // namespace

std::size_t packed_size(std::size_t dimension, std::size_t candidates) {
    const auto full_rows = candidates - candidates % lanes;
    if (candidates > capacity || dimension == 0 ||
        (full_rows != 0 && dimension > std::numeric_limits<std::size_t>::max() / full_rows)) {
        throw std::invalid_argument("invalid packed-window shape");
    }
    return full_rows * dimension;
}

void pack(const EmbeddingBuffer& embeddings, std::span<const std::size_t> rows, std::span<float> scratch) {
    const auto dimension = embeddings.dimension();
    const auto needed = packed_size(dimension, rows.size());
    if (scratch.size() < needed) { throw std::invalid_argument("packed-window scratch is too small"); }
    for (std::size_t first = 0; rows.size() - first >= lanes; first += lanes) {
        std::array<const float*, lanes> source;
        for (std::size_t lane = 0; lane < lanes; ++lane) {
            source[lane] = embeddings.row(rows[first + lane]).data();
        }
        auto* destination = scratch.data() + first * dimension;
        for (std::size_t feature = 0; feature < dimension; ++feature) {
            for (std::size_t lane = 0; lane < lanes; ++lane) {
                destination[feature * lanes + lane] = source[lane][feature];
            }
        }
    }
}

bool native_supported() noexcept {
    return detail::simd_hardware_supported() && detail::simd_platform_supported() && detail::simd_environment_supported();
}

std::size_t native_scalar(const EmbeddingBuffer& embeddings, std::span<const float> query,
                          std::span<const std::size_t> rows, std::span<float> output) {
    if (native_supported()) {
        return detail::score_candidates_native_scalar(embeddings, query, rows, output);
    }
    return detail::score_candidates_scalar(embeddings, query, rows, output);
}

std::size_t prepacked_scores(const EmbeddingBuffer& embeddings, std::span<const float> query,
                             std::span<const std::size_t> rows, std::span<float> output,
                             std::span<const float> packed) {
    if (!detail::simd_scoring_eligible(embeddings, query, rows, output)) {
        return detail::score_candidates_scalar(embeddings, query, rows, output);
    }
    if (packed.size() < packed_size(query.size(), rows.size())) {
        throw std::invalid_argument("packed-window input is too small");
    }
    return score_groups(embeddings, query, rows, output, packed);
}

std::size_t pack_and_score(const EmbeddingBuffer& embeddings, std::span<const float> query,
                           std::span<const std::size_t> rows, std::span<float> output, std::span<float> scratch) {
    if (!detail::simd_scoring_eligible(embeddings, query, rows, output)) {
        return detail::score_candidates_scalar(embeddings, query, rows, output);
    }
    pack(embeddings, rows, scratch);
    return score_groups(embeddings, query, rows, output, scratch);
}

} // namespace vectorforge::benchmark::scorer
