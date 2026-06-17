# PrintObjects

PrintObjects is a small Python utility for printing the structure of complex
Python objects, with special handling for deep learning data such as
`torch.Tensor`, `numpy.ndarray`, nested batches, metric dictionaries, and
objects with attributes.

It is useful when debugging dataloaders, model outputs, activation snapshots,
loss/metric bundles, and other nested objects where a normal `print()` is too
verbose or not structured enough.

## What It Prints

- Simple values: `int`, `float`, `bool`, and `str`
- Tensor-like values: type, shape, and either full small values or the first
  element for larger tensors/arrays
- Dictionaries: keys and nested values
- Lists and tuples: length, simple values, or selected nested elements
- Sets: length and contained values
- Plain Python objects: public attributes from `__dict__`

The main entry point is `pobj()` in `PrintObjects2.9.py`.

## Requirements

- Python 3.10+
- PyTorch
- NumPy

The verified environment for this repository is:

```bash
/media/zhangbolin/conda_envs/unet7Full/bin/python
```

## Usage

Because the current filename is `PrintObjects2.9.py`, it cannot be imported with
a normal `import PrintObjects2.9` statement. Load it by file path:

```python
import importlib.util
from pathlib import Path

tool_path = Path("PrintObjects2.9.py")
spec = importlib.util.spec_from_file_location("printobjects29", tool_path)
printobjects = importlib.util.module_from_spec(spec)
spec.loader.exec_module(printobjects)

printobjects.pobj(my_object, prefix="batch", num_toprint=2)
```

Common parameters:

- `obj`: the object to inspect
- `prefix`: label used at the start of printed paths
- `num_toprint`: number of repeated list/tuple items to inspect
- `ptype`: output wrapper style; default `"#"` prefixes output with `#`

## Example Test Script

`example_deep_learning_usage.py` builds a realistic segmentation-style training
snapshot containing:

- image and mask tensors
- class names and per-sample metadata
- NumPy metrics such as a confusion matrix
- activation tensors and a feature pyramid
- scalar training losses

It captures the output from `pobj()`, validates important fragments, and prints
the rendered structure.

Run it with the requested conda environment:

```bash
/media/zhangbolin/conda_envs/unet7Full/bin/python example_deep_learning_usage.py
```

Expected final line:

```text
All PrintObjects assertions passed.
```
