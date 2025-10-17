# Deploy 3.5x faster Flux Kontext Dev endpoint on Amazon Sagemaker

This sample showcases how to optimise and deploy Flux Kontext dev from Black Forest Lab (available on <a href="https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev">HuggingFace</a>) using <a href="https://aws.amazon.com/sagemaker/">Amazon Sagemaker</a> and <a href="https://github.com/PrunaAI">Pruna open source library</a>.

NOTE: Usage of Flux Kontext Dev is subject to licensing available <a href="https://github.com/black-forest-labs/flux/blob/main/model_licenses/LICENSE-FLUX1-dev">here</a>.

# Optimisation benchmark 

Optimisation implemented in this sample shows a 3.5x speed-up (63sec > 21sec) with similar output quality.  

## Original image

<img src="dogs.jpeg" width="640">

Image  from <a href="https://www.pexels.com/">Pexels</a>, royalty free stock image.

## Parameters

- Prompt: <i>Add a fun hat to the dog on the right and a top hat to the dog on the left</i>
- num_inference_steps = 50
- guidance_scale = 2.5

## Flux Kontext

<img src="dogs_with_hats_flux_kontext_vanilla.jpeg" width="640">

Inference time: 63 sec. on G6e.xlarge

## Flux context smashed with Pruna Open source

<img src="dogs_with_hats_smashed_model.jpeg" width="640">

Inference time: 21 sec. on G6e.xlarge

# Configuration

## Smash config

Pruna open source library requires a Smash config to perform the optimisation. Here's the smash config used to obtain 3.5x speed up and similar output quality.

<code>
smash_config = SmashConfig()<br>
smash_config["cacher"] = "fora"<br>
smash_config["fora_interval"] = 2 <br>
smash_config["compiler"] = "torch_compile"<br>
smash_config["torch_compile_mode"] = "max-autotune-no-cudagraphs"<br>
smash_config["quantizer"] = "torchao"<br>
smash_config["torchao_quant_type"] = "int8dq"<br>
smash_config["torchao_excluded_modules"] = "norm+embedding" <br>
smash_config["torch_compile_make_portable"] = True<br>
</code>

## Pytorch version

At time of writing, PyTorch DLC is not available for PyTorch 2.7.0 requiring upgrade from 2.6 in training job and endpoint deployment.

# Flux Kontext Pruna Sagemaker Notebook

The notebook provides a step-by-step guidance to optimise and deploy Flux Kontext Dev with Amazon Sagemaker and Pruna. It has been tested with G6e.xlarge instances on Amazon Sagemaker Training jobs to prepare the model and Amazon Sagemaker Real-time endpoints to deploy the optimized version.

## Main steps of the provided notebook

1) Packaging inference code to S3
2) Smashing model with Pruna in an Amazon Sagemaker training job using a remote function
3) Storing the optimised model use in S3
4) Deploying the model to a real time sagemaker endpoint
5) Testing inference

# Call to action

This notebook demonstrates how to optimise Flux Kontext Dev model with Pruna and Amazon Sagemaker. It can be adapted to other models to suit your usecases and requirements.

