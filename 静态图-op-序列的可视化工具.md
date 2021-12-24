## 简介
MegEngine 支持动态图和静态图两种训练模式，静态图因为具有全局信息能做更多优化一般性能会更好一些。此工具用来查看静态图的 op 序列，有助于理解 MegEngine 的静态图做了哪些优化。查看工具见[这里](https://github.com/MegEngine/MegEngine/blob/master/imperative/python/megengine/tools/draw_graph.py)。

## 前期准备
通过 `megengine.core.tensor.megbrain_graph.Graph._to_json` 得到静态图描述 json 文件。

## 如何使用

执行测试命令：`python3 -m megengine.tools.draw_graph -i dump.json -o dump.dot`

将 dot 转为常用的 png 格式，可直接查看 op 之间的链接关系： `dot -Tpng dump.dot -o dump.png`
