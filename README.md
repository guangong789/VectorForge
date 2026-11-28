# VectorForge

**用 C++20 实现带元数据过滤的精确向量检索**

VectorForge 扫描类型化的元数据列，对命中的行主序 FP32 向量计算点积，返回顺序确定的 Top-K 结果。CPU 核心库在单机上同步执行，独立的 C++ 示例支持批量运行查询。CUDA 实验用于研究设备驻留与评分。

## 架构

~~~mermaid
flowchart LR
    raw["原始输入"] --> validate["验证输入"]
    snapshot["ValidatedDataset 快照"] --> trusted["验证查询和谓词"]
    trusted --> bind["按条件绑定谓词"]
    validate --> scan["BatchView 扫描"]
    bind --> scan
    scan --> score["32 项候选窗口与标量评分"]
    score --> topk["有界堆与结果排序"]
~~~

- **存储与视图。** `ColumnBatch` 拥有类型化列，`EmbeddingBuffer` 拥有行主序向量。`BatchView` 借用底层数据，返回结果独立持有 ID 和分数。
- **查询与聚合。** `execute_batched` 的原始输入和可信重载共享扫描、评分与排名。COUNT、SUM 和仿射 SUM 在成功路径上无需堆分配。两种 SUM 均读取 `int32_t` 列并按行累加到 `int64_t`，逐步检查溢出。

## 设计决策与运行边界

### 为什么保留原始入口，还要做不可变快照？

原始入口借用数据，每次调用都做输入验证。`ValidatedDataset` 在准入时深拷贝列、向量和记录 ID，检查行数对齐、浮点值有限和 ID 唯一性。深拷贝隔绝调用方可能保留的可写别名，代价是准入时的复制，以及源数据和快照共存时的两份存储。可信查询可以复用数据验证，多条查询也可以共享同一份快照。[快照契约](include/vectorforge/validated_dataset.hpp)

### 短谓词的栈上绑定

可信入口先验证全部谓词，再把短列表绑定到栈上的类型化列指针。逐行扫描时可直接读列，省去重复的列查找、类型检查和批切片，仍按传入顺序短路求值。四项是固定栈容量的取舍，长列表和原始入口继续走原有匹配器。空列表匹配所有行，K=0 仍完成验证。[谓词绑定实现](src/execution/prepared_predicates.hpp)

### 评分窗口与有界 Top-K

窗口只保存全局行号和分数，两组数组在 64 位平台上共占 384 字节。满 32 项或到达批末时提交评分，用固定空间分摊评分调用开销。堆最多保留 K 项，堆顶是当前保留项中排名最差的一项。对 M 个命中项，评分与排名的额外空间为 `O(32 + min(K, M))`。结果按分数降序、同分按记录 ID 升序排列，正零和负零视为同分。[扫描与堆维护](src/execution/batched_executor.cpp)

### 为什么生产路径保留标量 `std::fma`？

Contract S 要求从 `+0.0f` 开始按维度顺序执行 FP32 FMA，并在每一步检查有限性。遇到溢出时，执行器先处理已完成的有限分数，保留较早的堆分配失败优先级。替换 `fmaf` 的测试显示，native scalar 和 AVX2 即使产生相同的分数位和浮点异常标志，`errno` 行为也可能不同。生产路径因此保留标量数学提供方，构建时关闭 fast-math。[标量评分](src/scoring/candidate_scoring.cpp)

### 查询级并行与调度

各查询共享不可变快照，独立完成扫描、评分和排名。这种划分保留了单条查询的评分顺序和错误边界，让 `QueryBatch::execute` 按请求索引分别交付结果或异常。省略预算时直接串行，否则每次调用最多启动 `min(预算, 请求数)` 个 worker。默认按连续区间分配。重请求集中在相邻位置时，轮询可以把它们分散给多个 worker，动态调度让空闲 worker 继续领取请求。收益取决于请求顺序和评分成本。[批量查询契约](examples/integration/ai_retrieval/README.md)

### CUDA 实验的数值契约

独立 CUDA 子项目研究设备驻留、评分、检索和放置。Contract G 使用舍入到最近值的 FP32 FMA，按维度顺序计算并保留渐进下溢。设备记录首个非有限中间值所在的维度，主机检查候选状态后再发布排名。该契约覆盖设备分数与失败状态。CPU 核心的浮点环境与数学提供方行为由 Contract S 约束。[CUDA 实验指南](examples/experimental/cuda_scoring/README.md)

## 性能

测量使用 Intel Core i9-12900H、WSL2、GCC 13.4 和 CMake Release（`-O3 -DNDEBUG`）。下列生产路径数据来自 M3，工作负载均为 100,000 行、128 维、K=20，扫描批大小为 1,024。

**可信查询 Q1。** 在三个谓词、1% 命中率的负载上，集成前后的延迟中位数为 **531 µs → 398 µs**。首轮和独立复测各有 16 组配对，配对耗时降幅的中位数分别为 **25.8%** 和 **18.6%**。计时覆盖完整查询，包括谓词绑定和临时状态销毁。快照准入、结果校验和返回结果的销毁在计时之外。密集和空谓词对照接近持平。用独立可执行文件对比时，五谓词回退路径比集成前慢 **5.2%**。

**批量查询 Q8。** 每种模式预热两轮，再测量 12 轮。下表为整批完成时间的中位数，包含浮点环境设置、线程启动与 join，以及结果返回。快照准入和结果校验在计时之外。

| 工作负载 | 直接串行（ms） | 连续分配，4 worker（ms） | 轮询，4 worker（ms） | 动态调度，4 worker（ms） |
| --- | ---: | ---: | ---: | ---: |
| 稀疏（1% 命中） | 3.29 | 1.02 | — | — |
| 密集（90% 命中） | 107.31 | 28.22 | — | — |
| 混合（先四个稀疏查询，再四个无过滤查询） | 57.19 | 28.50 | 14.79 | 14.94 |

按未四舍五入的中位数计算，四 worker 连续分配的加速比分别为 **3.21×** 和 **3.80×**。

**评分实验。** 在 128 维的密集候选窗口暖缓存回放中，packed AVX2 的吞吐量为生产标量评分的 **2.44×**。计时覆盖将数据打包到可复用缓冲区以及评分，衡量的是评分阶段吞吐量。

## 验证

最终依赖修正验证通过默认 CPU 测试 **12/12**、研究构建测试 **34/34**，以及独立 C++ 示例的两种配置。四份历史 golden 输出逐字节一致。测试用独立的 `execute_scalar_reference` 核对结果 ID 的顺序和分数位。此前的 M3 验证通过了 72 组有序候选窗口对照，以及 ASan、UBSan、LSan 和 TSan 检查。

最终 CUDA 验证编译并链接了六个可执行文件和 placement 模块。在 RTX 3060 Laptop GPU（SM 8.6）与 CUDA 12.4.131 上，实机门禁全部通过，包括 placement 模块加载。混合检索的 Compute Sanitizer `memcheck` 和 `initcheck` 均未报告错误。验证范围以实际使用的工具链、设备和浮点环境为限。

公共接口见 [include/vectorforge](include/vectorforge)。CPU 实现按[数据所有权](src/data)、[执行](src/execution)和[评分](src/scoring)组织。回归测试位于 [tests](tests)，可选的 benchmark 和研究内核位于 [benchmarks](benchmarks)。

<a name="build-test-and-run"></a>

## 快速开始

在仓库根目录运行。需要 CMake 3.20+ 和 C++20 编译器。

~~~sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j 4 && ctest --test-dir build-release --output-on-failure
~~~

<details>
<summary>复现 Q8 混合负载</summary>

~~~sh
cmake -S examples/integration/ai_retrieval -B build-consumer -DCMAKE_BUILD_TYPE=Release \
  -DVECTORFORGE_SOURCE_DIR="$PWD" -DVECTORFORGE_BUILD_AI_RETRIEVAL_WORKLOAD=ON
cmake --build build-consumer -j 4
build-consumer/vectorforge_ai_retrieval_workload N100K-S1 --query-batch --mixed --workers 4 --policy s1 --policy s2
~~~

</details>
