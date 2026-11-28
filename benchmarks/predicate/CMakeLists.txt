add_library(vectorforge_predicate_executor OBJECT ../../src/execution/batched_executor.cpp)
target_compile_definitions(vectorforge_predicate_executor PRIVATE
    "$<TARGET_PROPERTY:vectorforge,COMPILE_DEFINITIONS>" VECTORFORGE_PREDICATE_STUDY)
target_include_directories(vectorforge_predicate_executor PRIVATE .)

add_executable(vectorforge_predicate_study main.cpp)
target_link_libraries(vectorforge_predicate_study PRIVATE vectorforge_predicate_executor vectorforge_benchmark_support)
target_include_directories(vectorforge_predicate_study PRIVATE ..)
set(predicate_targets vectorforge_predicate_executor vectorforge_predicate_study)

if(BUILD_TESTING)
    add_executable(vectorforge_predicate_checks checks.cpp)
    target_link_libraries(vectorforge_predicate_checks PRIVATE vectorforge_predicate_executor)
    list(APPEND predicate_targets vectorforge_predicate_checks)
    add_test(NAME bound_predicate_equivalence COMMAND vectorforge_predicate_checks)
    if(TARGET vectorforge_fmaf_errno_provider)
        add_test(NAME bound_predicate_provider_substitution COMMAND ${CMAKE_COMMAND} -E env
            "LD_PRELOAD=$<TARGET_FILE:vectorforge_fmaf_errno_provider>"
            $<TARGET_FILE:vectorforge_predicate_checks> --check-provider)
        add_dependencies(vectorforge_predicate_checks vectorforge_fmaf_errno_provider)
        set_tests_properties(bound_predicate_provider_substitution PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()

foreach(target IN LISTS predicate_targets)
    target_link_libraries(${target} PRIVATE VectorForge::vectorforge)
    target_include_directories(${target} PRIVATE ../../src)
    target_compile_options(${target} PRIVATE "$<TARGET_PROPERTY:vectorforge,COMPILE_OPTIONS>")
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF INTERPROCEDURAL_OPTIMIZATION FALSE
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endforeach()
