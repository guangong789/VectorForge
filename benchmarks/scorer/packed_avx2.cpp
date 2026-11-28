#include "scoring.hpp"
#include "numeric_contract.hpp"

#include <immintrin.h>

namespace vectorforge::benchmark::scorer {

bool score_packed_eight(std::span<const float> query, std::span<const float> packed, std::span<float> output) {
    auto sum = _mm256_setzero_ps();
    for (std::size_t feature = 0; feature < query.size(); ++feature) {
        const auto values = _mm256_loadu_ps(packed.data() + feature * lanes);
        sum = _mm256_fmadd_ps(_mm256_set1_ps(query[feature]), values, sum);
        const auto magnitude = _mm256_andnot_ps(_mm256_set1_ps(-0.0F), sum);
        if (_mm256_movemask_ps(_mm256_cmp_ps(magnitude,
                _mm256_set1_ps(std::numeric_limits<float>::max()), _CMP_LE_OQ)) != 255) { return false; }
    }
    _mm256_storeu_ps(output.data(), sum);
    return true;
}

} // namespace vectorforge::benchmark::scorer
