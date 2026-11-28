#pragma once

#include "scoring/candidate_scoring_simd.hpp"
#include "vectorforge/embedding_buffer.hpp"

namespace vectorforge::benchmark::scorer {

inline constexpr std::size_t lanes = 8;
inline constexpr auto capacity = detail::candidate_window_capacity;

// Only complete groups are packed. Tails use the production scalar provider.
std::size_t packed_size(std::size_t dimension, std::size_t candidates);
void pack(const EmbeddingBuffer&, std::span<const std::size_t>, std::span<float> scratch);

std::size_t native_scalar(const EmbeddingBuffer&, std::span<const float>, std::span<const std::size_t>, std::span<float>);

// `packed` must correspond to exactly these rows and dimension; `scratch`
// is caller-owned. The two storage paths share the same scoring implementation.
std::size_t prepacked_scores(const EmbeddingBuffer&, std::span<const float>, std::span<const std::size_t>,
                             std::span<float> output, std::span<const float> packed);
std::size_t pack_and_score(const EmbeddingBuffer&, std::span<const float>, std::span<const std::size_t>,
                           std::span<float> output, std::span<float> scratch);

bool native_supported() noexcept;

// Private ISA object. Wrapper preflights the full group and controls, and
// handles ordered scalar replay. Failed groups publish no scores.
bool score_packed_eight(std::span<const float> query, std::span<const float> packed, std::span<float> output);

int check(bool expect_provider);

} // namespace vectorforge::benchmark::scorer
