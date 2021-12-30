## 简介

分别使用 load and run 单线程和多线程运行模型，查看多线程运行和单线程运行的性能提升比例，比例越大说明模型的可并行度越大，比例越小说明并行度越低。查看工具见[这里](https://github.com/MegEngine/MegEngine/tree/master/tools/evaluation_model_parallelism.py) 。

## 前期准备

在目标环境上编译好 MegEngine 加载并运行模型的工具 load and run， 如何编译参考[使用指南](https://megengine.org.cn/doc/stable/zh/user-guide/tools/load-and-run.html)

## 如何使用

输入： MegEngine 模型。

输出： MegEngine 运行性能数据。

执行命令：

python3 evaluation_model_parallelism.py --model_file ./resnet50 --load_and_run_file ./load_and_run
