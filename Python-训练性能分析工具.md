## 简介

对给定的训练程序，记录训练过程并以通用格式存储，可在浏览器上可视化。查看工具见[这里](https://github.com/MegEngine/MegEngine/blob/master/imperative/python/megengine/tools/profiler.py)。


## 如何使用

输入: 需要一个 MegEngine 的训练程序(称之为 train.py，其中包含一个典型的 MegEngine 训练过程)。

输出: 一些记录 profile 过程的 json 文件，默认在 profile 子目录下，可用 https://ui.perfetto.dev/ 进行加载并且可视化

执行命令: `python3 -m megengine.tools.profiler train.py`

可视化：