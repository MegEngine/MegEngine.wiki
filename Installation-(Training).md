> This is same content as our documentation: https://megengine.org.cn/doc/stable/en/user-guide/install/index.html
## System Requirements

* Python Version: 3.5 / 3.6 / 3.7 / 3.8
* CPU Arch: x86
* Operating System: Linux-64bit / Windows-64bit / MacOS-10.14 or higher
* CUDA: CUDA capability >= 5.2 (if no CUDA is found, MegEngine will use CPU as default device instead)

## Using package management 
Install by the following command

    python3 -m pip install megengine

Use `python3 -m pip install megengine -f https://megengine.org.cn/whl/mge.html` for better download speed if you are in China.

## What Next

### Validation

```python3
import megengine as mge

print(mge.tensor(1))
```

### Learn basic concept
See https://megengine.org.cn/doc/stable/en/getting-started/beginner/megengine-basic-concepts.html