## 简介

分别使用 load and run 单线程和多线程运行模型，查看多线程运行和单线程运行的性能提升比例，比例越大说明模型的可并行度越大，比例越小说明并行度越低。

## 如何使用

输入： MegEngine 模型。

输出： MegEngine 运行性能数据。

执行命令：

load and run 使用参考[使用指南](https://megengine.org.cn/doc/stable/zh/user-guide/tools/load-and-run.html)

单线程： ./load_and_run ./models/resnet50.mge

多线程： ./load_and_run ./models/resnet50.mge  --multithread 4
