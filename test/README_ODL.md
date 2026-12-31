# On-Device Learning with MATCH

MATCH compiles Relay graphs for embedded execution. For on-device learning
(ODL), MATCH accepts forward and backward Relay graphs together with their
parameter file and generates the corresponding C application for the PULP Open
multi-core cluster (and for GAP9).

## Main ODL features

- **Relay frontend for ODL graphs.** `test_odl.py` loads Relay files using the
  `relay_odl` input mode. Forward (`model_graph_fw.relay`) and backward
  (`model_graph_bw.relay`) graphs are compiled through the same flow, together
  with a shared parameter file.
- **Graph executor.** ODL applications are generated with
  `--executor graph`. The graph executor emits a standalone C application that
  orchestrates graph nodes and their memory transfers.
- **Memory planning.** MATCH automatically plans on-chip/off-chip memory for
  graph tensors: tensors are allocated in L1/L2 where possible, remaining
  tensors and parameters are placed in external memory (L3), and the
  corresponding input/parameter files are generated.
- **PULP Open target.** `--target pulp_open` targets the 8-core RISC-V
  PULP-Open cluster. Target parameters live in `test/targets/pulp_open.py`
  (cluster core count, L1 scratchpad and L2 shared memory sizes, flash size,
  transfer mode, etc.). MATCH generates the C application and build files;
  building and running it can then be done with an existing
  [PULP SDK](https://github.com/pulp-platform/pulp-sdk) checkout.
- **Training and backward patterns.** The PULP cluster backend includes
  partitioning patterns for ODL operators, including FP32 forward/training
  convolutions (`conv2d_train`, `conv2ddw_train`), transposed convolutions
  (`conv2d_transpose`), weight gradients (`conv2d_grad_params`), and backward
  instance-normalization tails. The generated kernels use the PULP-TrainLib
  sources under `test/targets/modules/libs/pulp_train/`.
- **Profiling.** Generated ODL applications report per-node cycles, memory
  transfer bytes/cycles, input loading cycles, and peak dynamic L2 memory
  usage in the run output.

## Repository fixtures

Ready-to-compile Relay fixtures are available under `test/models/odl/`:

```text
test/models/odl/
├── test_model/   # minimal forward/backward examples
├── conv_block/   # small convolution block
├── kws/          # keyword spotting
├── vww/          # visual wake words
└── imcls/        # image classification
```

Each directory contains:

```text
model_graph_fw.relay   # forward graph
model_graph_bw.relay   # backward graph
model_params.txt       # parameters for both graphs
```

## Getting started

These instructions assume you are in the `match/` directory and that MATCH
(including its Python/TVM environment) is installed.

### 1. Activate the MATCH environment

```bash
cd match
source sourceme.sh
```

### 2. Generate an application with MATCH

For example, the minimal forward model:

```bash
python test/test_odl.py \
  --target pulp_open \
  --relay_model "$PWD/test/models/odl/test_model/model_graph_fw.relay" \
  --relay_params_filename "$PWD/test/models/odl/test_model/model_params.txt" \
  --executor graph
```

The corresponding backward model:

```bash
python test/test_odl.py \
  --target pulp_open \
  --relay_model "$PWD/test/models/odl/test_model/model_graph_bw.relay" \
  --relay_params_filename "$PWD/test/models/odl/test_model/model_params.txt" \
  --executor graph
```

For a larger example, replace `test_model` with `kws`, `vww`, or `imcls`, and
select `model_graph_fw.relay` or `model_graph_bw.relay` as appropriate.

By default MATCH writes the generated application to
`test/builds/last_build/`. **Each invocation overwrites `last_build`**, so
build, run, or archive the application before launching the next compilation.

### 3. Build and run the generated application

MATCH itself only generates the application and its build files; it does not
ship or set up a PULP SDK. The generated application in
`test/builds/last_build/` can subsequently be built and executed using an
existing [PULP SDK](https://github.com/pulp-platform/pulp-sdk) installation for
the PULP Open target (including a GVSoC-enabled PULP Open setup). Refer to the
[PULP SDK documentation](https://github.com/pulp-platform/pulp-sdk) for
building and running PULP Open applications.

## Memory configuration

For `pulp_open`, the target-side memory sizes are defined in
`test/targets/pulp_open.py`, notably:

```python
L1_SCRATCHPAD_KB_SIZE = ...
L2_SHARED_MEM_KB_SIZE = ...
```

If the PULP SDK/GVSoC memory map used to build and run the generated
application differs from these values, keep the target configuration in sync
with it.

## Notes

- MATCH compiles existing forward and backward Relay graphs; the Relay files
  and parameter file are inputs to MATCH.
- Numerical equivalence with a reference implementation depends on
  floating-point rounding, operation ordering, and the internal accumulator
  and rounding behavior of the FPU used for execution or simulation. 
  Therefore bit-level equivalence between the generated application runs and
  high-level frameworks (e.g. Pythorch) cannot be guaranteed.