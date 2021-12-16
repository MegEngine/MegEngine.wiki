## 简介
逐个运行 functional op (注意不是所有的 functional op)，对比 MegEngine 与 PyTorch 的性能，通过量化结果来指导如何进行下一步的优化。

## 如何使用
命令行操作 `python3 -m megengine.tools.benchmark_op`
输入：无
输出：打印一个列表，对比在小输入和大输入的情况下 MegEngine 和 Pytorch 执行常见 functional op 的速度对比。

输出示例：
