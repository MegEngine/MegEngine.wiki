## 简介
逐个运行 functional op (注意不是所有的 functional op)，对比 MegEngine 与 PyTorch 的性能，通过量化结果来指导如何进行下一步的优化。

## 如何使用
命令行操作 `python3 -m megengine.tools.benchmark_op`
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
========== op: avg_pool2d
mge time: 0.07119126319885254
torch time: 0.008819103240966797
mge time: 0.07391586303710937
torch time: 0.09166851043701171
========== op: broadcast
mge time: 0.05051045417785645
torch time: 0.0023263931274414063
mge time: 0.42864093780517576
torch time: 0.002500104904174805
========== op: batchedmatmul
mge time: 0.05790281295776367
torch time: 0.020513916015625
mge time: 2.661501884460449
torch time: 2.5923228740692137
========== op: batchnrom2d
mge time: 0.11752882003784179
torch time: 0.08351788520812989
mge time: 1.0985169887542725
torch time: 1.0979385852813721
========== op: concat
mge time: 0.0523374080657959
torch time: 0.013364505767822266
mge time: 0.265153169631958
torch time: 0.2885002613067627
========== op: conv2d
mge time: 0.11823363304138183
torch time: 0.07491717338562012
mge time: 0.9334274291992187
torch time: 0.9433801651000977
========== op: conv3d
mge time: 0.12980380058288574
torch time: 0.10760445594787597
mge time: 0.8420690536499024
torch time: 0.8416126728057861
========== op: convTranspose2d
mge time: 0.10303692817687989
torch time: 0.07977137565612794
mge time: 1.1968723773956298
torch time: 1.1953866004943847
========== op: dropout
mge time: 0.38234753608703614
torch time: 0.020713663101196288
mge time: 0.6479250431060791
torch time: 0.09998135566711426
========== op: dw_conv2d
mge time: 0.09706354141235352
torch time: 0.02957324981689453
mge time: 0.43367996215820315
torch time: 0.32805352210998534
========== op: elemwise.unary
mge time: 0.04510917663574219
torch time: 0.007932043075561524
mge time: 0.0885852336883545
torch time: 0.08436784744262696
========== op: elemwise.binary
mge time: 0.02409987449645996
torch time: 0.008346891403198243
mge time: 0.12524833679199218
torch time: 0.12138924598693848
========== op: expand_dims
mge time: 0.03041815757751465
torch time: 0.0016479969024658203
mge time: 0.08841657638549805
torch time: 0.0016041278839111328
========== op: gelu
mge time: 0.018958044052124024
torch time: 0.011111164093017578
mge time: 0.10116901397705078
torch time: 0.08708410263061524
========== op: hswish
mge time: 0.04723525047302246
torch time: 0.010822439193725586
mge time: 0.0880821704864502
torch time: 0.08407449722290039
========== op: hsigmoid
mge time: 0.2552130699157715
torch time: 0.010670709609985351
mge time: 0.35265340805053713
torch time: 0.08409223556518555
========== op: isinf
mge time: 0.08695015907287598
torch time: 0.021886348724365234
mge time: 0.23378238677978516
torch time: 0.13914918899536133
========== op: indeixngMultiAxisVec
mge time: 0.2165511131286621
torch time: 0.13658852577209474
mge time: 0.21767244338989258
torch time: 0.13659586906433105
========== op: logsigmoid
mge time: 0.22646894454956054
torch time: 0.00996541976928711
mge time: 0.7421574592590332
torch time: 0.08565320968627929
========== op: leaky_relu
mge time: 0.17803611755371093
torch time: 0.01094207763671875
mge time: 0.38952021598815917
torch time: 0.08404617309570313
========== op: linear
mge time: 0.0844243049621582
torch time: 0.05335531234741211
mge time: 1.5932199001312255
torch time: 1.4970396518707276
========== op: matinv
mge time: 0.04061646461486816
torch time: 0.16318817138671876
mge time: 0.0824392318725586
torch time: 0.207080078125
========== op: matmul
mge time: 0.04864034652709961
torch time: 0.012675333023071288
mge time: 0.7487864017486572
torch time: 0.6839238166809082
========== op: max_pool2d
mge time: 0.07417950630187989
torch time: 0.016164112091064452
mge time: 0.07637357711791992
torch time: 0.07529330253601074
========== op: normal
mge time: 0.09922852516174316
torch time: 0.01607789993286133
mge time: 0.20712203979492189
torch time: 0.051941633224487305
========== op: prelu
mge time: 0.16023292541503906
torch time: 0.011645317077636719
mge time: 0.38963756561279295
torch time: 0.08408184051513672
========== op: reduce.max
mge time: 0.07808513641357422
torch time: 0.029464912414550782
mge time: 0.07493443489074707
torch time: 0.06128530502319336
========== op: reduce.mean
mge time: 0.07599906921386719
torch time: 0.013222599029541015
mge time: 0.07435154914855957
torch time: 0.04541616439819336
========== op: reduce.mean
mge time: 0.07812047004699707
torch time: 0.012673759460449218
mge time: 0.07301712036132812
torch time: 0.045397377014160155
========== op: relu
mge time: 0.02259969711303711
torch time: 0.0121368408203125
mge time: 0.0881810188293457
torch time: 0.08404374122619629
========== op: relu6
mge time: 0.11088728904724121
torch time: 0.010590744018554688
mge time: 0.17652101516723634
torch time: 0.08404006958007812
========== op: repeat
mge time: 0.9756251811981201
torch time: 0.18360557556152343
mge time: 1.2524398803710937
torch time: 2.7953939914703367
========== op: silu
mge time: 0.022674417495727538
torch time: 0.010395097732543945
mge time: 0.09013104438781738
torch time: 0.08497014045715331
========== op: split
mge time: 0.15155787467956544
torch time: 0.016763830184936525
mge time: 0.1539699077606201
torch time: 0.012303495407104492
========== op: sigmoid
mge time: 0.047626304626464847
torch time: 0.012740278244018554
mge time: 0.0889444351196289
torch time: 0.0845179557800293
========== op: softmax
mge time: 0.1779193878173828
torch time: 0.009798336029052734
mge time: 0.3678774833679199
torch time: 0.746113920211792
========== op: softplus
mge time: 0.17993531227111817
torch time: 0.008296632766723632
mge time: 0.5659281730651855
torch time: 0.08679828643798829
========== op: squeeze
mge time: 0.030648183822631837
torch time: 0.0016332626342773437
mge time: 0.0885347843170166
torch time: 0.001655435562133789
========== op: stack
mge time: 1.0605709552764893
torch time: 0.1555006980895996
mge time: 3.5281793594360353
torch time: 1.766942024230957
========== op: subtensor
mge time: 0.1784215450286865
torch time: 0.0031391143798828124
mge time: 0.1810140609741211
torch time: 0.0033694744110107423
========== op: topk
mge time: 0.0988189697265625
torch time: 0.019623279571533203
mge time: 0.11912493705749512
torch time: 0.15419163703918456
========== op: tile
mge time: 2.584824466705322
torch time: 0.01951122283935547
mge time: 7.245195055007935
torch time: 1.8723824977874757
========== op: transpose
mge time: 0.029787588119506835
torch time: 0.0031690120697021483
mge time: 1.1236105918884278
torch time: 0.003249502182006836
========== op: where
mge time: 0.9816041946411133
torch time: 0.026751947402954102
mge time: 3.4988474369049074
torch time: 0.14891066551208496
========== op: uniform
mge time: 0.22501759529113768
torch time: 0.015633201599121092
mge time: 0.23469600677490235
torch time: 0.043993377685546876
| opr_name             |   time(mge/pytorch; small input) |   time(mge/pytorch; large input) |
|----------------------|----------------------------------|----------------------------------|
| adaptive_avg_pool2d  |                             6.13 |                             0.24 |
| adaptive_max_pool2d  |                             5.72 |                             0.24 |
| argsort              |                             3.82 |                             0.57 |
| avg_pool2d           |                             8.07 |                             0.81 |
| broadcast            |                            21.71 |                           171.45 |
| batchedmatmul        |                             2.82 |                             1.03 |
| batchnrom2d          |                             1.41 |                             1    |
| concat               |                             3.92 |                             0.92 |
| conv2d               |                             1.58 |                             0.99 |
| conv3d               |                             1.21 |                             1    |
| convTranspose2d      |                             1.29 |                             1    |
| dropout              |                            18.46 |                             6.48 |
| dw_conv2d            |                             3.28 |                             1.32 |
| elemwise.unary       |                             5.69 |                             1.05 |
| elemwise.binary      |                             2.89 |                             1.03 |
| expand_dims          |                            18.46 |                            55.12 |
| gelu                 |                             1.71 |                             1.16 |
| hswish               |                             4.36 |                             1.05 |
| hsigmoid             |                            23.92 |                             4.19 |
| isinf                |                             3.97 |                             1.68 |
| indeixngMultiAxisVec |                             1.59 |                             1.59 |
| logsigmoid           |                            22.73 |                             8.66 |
| leaky_relu           |                            16.27 |                             4.63 |
| linear               |                             1.58 |                             1.06 |
| matinv               |                             0.25 |                             0.4  |
| matmul               |                             3.84 |                             1.09 |
| max_pool2d           |                             4.59 |                             1.01 |
| normal               |                             6.17 |                             3.99 |
| prelu                |                            13.76 |                             4.63 |
| reduce.max           |                             2.65 |                             1.22 |
| reduce.mean          |                             5.75 |                             1.64 |
| reduce.mean          |                             6.16 |                             1.61 |
| relu                 |                             1.86 |                             1.05 |
| relu6                |                            10.47 |                             2.1  |
| repeat               |                             5.31 |                             0.45 |
| silu                 |                             2.18 |                             1.06 |
| split                |                             9.04 |                            12.51 |
| sigmoid              |                             3.74 |                             1.05 |
| softmax              |                            18.16 |                             0.49 |
| softplus             |                            21.69 |                             6.52 |
| squeeze              |                            18.77 |                            53.48 |
| stack                |                             6.82 |                             2    |
| subtensor            |                            56.84 |                            53.72 |
| topk                 |                             5.04 |                             0.77 |
| tile                 |                           132.48 |                             3.87 |
| transpose            |                             9.4  |                           345.78 |
| where                |                            36.69 |                            23.5  |
| uniform              |                            14.39 |                             5.33 |


