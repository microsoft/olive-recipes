# Deepseek R1 7B Model Optimization

This directory demonstrates the optimization of the [Deepseek r1-7b](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B) model using the QAIRT Pipeline API.

## Overview

This workflow uses the `QairtPipelinePass` to perform quantization, model transformation, DLC conversion, and HTP compilation in a single YAML-recipe-driven pass.

After the pipeline pass, a `QairtEncapsulation` pass wraps the compiled DLC in an ONNX protobuf and exports a directory compatible with onnxruntime-genai.


## Requirements

**Validated host configuration:**
* Ubuntu 22.04
* Python 3.12.0
* qairt-dev 0.14.0
* QAIRT 2.51.40

**Validated SoCs:**

The following SoC recipes were validated using target devices in the [Qualcomm Device Cloud](https://qdc.qualcomm.com/):

* Snapdragon X2 Elite
* Snapdragon X Elite

Other configurations may work but have not been validated.

## Preparation Instructions

1. Install olive-ai[qairt]

```bash
pip install olive-ai[qairt]
pip list | grep qairt-dev  # Ensure the proper qairt-dev version was installed
pip install qairt-dev[pipeline,onnx]==0.14.0  # Install the proper qairt-dev version, if not installed
```

2. (Optional) Use qairt-vm to install a non-default version of QAIRT (2.51.40) and set QAIRT_SDK_ROOT

```bash
# List available QAIRT SDK versions
qairt-vm fetch --list

# Download non-default version of QAIRT SDK
qairt-vm fetch -v <version>

# Set QAIRT_SDK_ROOT to download location of QAIRT SDK
# By default, /opt/qcom/aistack/qairt/<version>
# Note: No further QAIRT SDK installation steps are required when using qairt-dev
export QAIRT_SDK_ROOT=/path/to/qairt/sdk
```

3. Install model-specific requirements

```bash
pip install -r req.txt
```

4. Run Olive recipe

For Snapdragon X2 Elite:
```bash
olive run --config x2_elite_config.json
```

For Snapdragon X Elite:
```bash
olive run --config x_elite_config.json
```

## Execution Instructions

The output of the above olive recipe is a directory validated with the following onnxruntime dependency versions on Snapdragon X2 Elite and Snapdragon X Elite.

```bash
> python --version
3.12.10
> pip install onnxruntime==1.31.1 onnxruntime-genai==0.19.0 onnxruntime-qnn==2.7.0
```

Please see the following script in the onnxruntime-genai repository for [an example of how to run this model directory](https://github.com/microsoft/onnxruntime-genai/blob/main/examples/python/model-qa.py).
