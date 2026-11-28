if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8 OR
   NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" OR
   NOT CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$" OR MSVC)
    message(FATAL_ERROR "The private scorer study requires GNU/Clang targeting 64-bit x86")
endif()

# V1 is the very same scalar TU, recompiled with the native options and a
# private symbol. The default library and its provider keep their original flags.
add_library(vectorforge_study_scalar OBJECT ../../src/scoring/candidate_scoring.cpp)
target_compile_definitions(vectorforge_study_scalar PRIVATE score_candidates_scalar=score_candidates_native_scalar)
add_library(vectorforge_study_packed OBJECT packed_avx2.cpp)
foreach(target vectorforge_study_scalar vectorforge_study_packed)
    target_compile_options(${target} PRIVATE -march=x86-64 -mtune=generic -mavx2 -mfma)
endforeach()

add_executable(vectorforge_scorer_study main.cpp scoring.cpp checks.cpp)
target_link_libraries(vectorforge_scorer_study PRIVATE vectorforge_study_scalar vectorforge_study_packed
    vectorforge_benchmark_support)
target_include_directories(vectorforge_scorer_study PRIVATE ..)
target_compile_options(vectorforge_scorer_study PRIVATE -frounding-math)
foreach(target vectorforge_study_scalar vectorforge_study_packed vectorforge_scorer_study)
    target_link_libraries(${target} PRIVATE VectorForge::vectorforge)
    target_include_directories(${target} PRIVATE ../../src)
    target_compile_options(${target} PRIVATE -fno-lto -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion)
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF INTERPROCEDURAL_OPTIMIZATION FALSE)
endforeach()
set_target_properties(vectorforge_scorer_study PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

if(BUILD_TESTING)
    add_test(NAME controlled_scorer_semantics COMMAND vectorforge_scorer_study --check)
    if(TARGET vectorforge_fmaf_errno_provider)
        add_test(NAME controlled_scorer_provider_substitution COMMAND ${CMAKE_COMMAND} -E env
            "LD_PRELOAD=$<TARGET_FILE:vectorforge_fmaf_errno_provider>"
            $<TARGET_FILE:vectorforge_scorer_study> --check-provider)
        add_dependencies(vectorforge_scorer_study vectorforge_fmaf_errno_provider)
        set_tests_properties(controlled_scorer_provider_substitution PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()
