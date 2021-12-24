## 简介
逐个运行 functional op (注意不是所有的 functional op)，对比 MegEngine 与 PyTorch 的性能，通过量化结果来指导如何进行下一步的优化。查看工具见[这里](https://github.com/MegEngine/MegEngine/blob/master/imperative/python/megengine/tools/benchmark_op.py)。

## 如何使用
命令行操作 `python3 -m ./benchmark_op.py`

输入：无

输出：打印一个列表，对比在小输入和大输入的情况下 MegEngine 和 Pytorch 执行常见 functional op 的速度对比。

输出示例：

========== op: adaptive_avg_pool2d

mge time: 0.09684557914733886

torch time: 0.01579766273498535

mge time: 0.09882664680480957

torch time: 0.4039525032043457

========== op: adaptive_max_pool2d

mge time: 0.10645761489868164

torch time: 0.018621158599853516

mge time: 0.09571657180786133

torch time: 0.39874963760375975

========== op: argsort

mge time: 0.16128296852111818

torch time: 0.042242813110351565

mge time: 0.13520259857177735

torch time: 0.2363724708557129


