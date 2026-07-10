"""medassist.specialists.aws_serving - serve the two fine-tuned specialists inside the AWS account.

Both LoRA specialists run on the laptop through v4-v11: the FLAN-T5 summarizer and the DistilBERT
classifier. This module gives each an in-account home, and the two homes are NOT the same, because
the model shape decides the path:

- The summarizer is a generative seq2seq family (Flan), a SUPPORTED Bedrock Custom Model Import
  architecture (Custom Model Import takes Llama, Mistral/Mixtral, Flan, Granite). Its LoRA adapter is
  merged into the base with merge_and_unload(), saved as full Safetensors, uploaded to S3, and
  imported with bedrock create_model_import_job. The agent then calls it through the same model API
  it already uses, bedrock-runtime invoke_model.
- The classifier is a bare encoder plus a classification head, a discriminative model that Custom
  Model Import does NOT support. It is deployed as a SageMaker real-time endpoint (sagemaker.serve
  ModelBuilder, the sagemaker SDK v3 deploy path) and called with sagemaker-runtime invoke_endpoint.

serving_backend() reads config.specialist_backend ("local" or "aws") so specialist_tools' summarize
and classify @tools can branch on it: the @tool name, description, and args_schema never change, and
neither does the agent graph or the delegation policy. Only the serving backend moves in-account.
"""

from __future__ import annotations

import json

import boto3

from medassist.config import get_settings
from medassist.specialists.data_summ import SUMM_PREFIX


def merge_summarizer_for_bedrock(
    adapter_dir: str, base_model: str = "google/flan-t5-base", out_dir: str = "summarizer_merged"
) -> str:
    """Fold the summarizer's LoRA adapter into its base and save full Safetensors weights.

    Custom Model Import needs the FULL merged weights, not a LoRA adapter. Loads base_model, wraps it
    with the saved adapter via PeftModel.from_pretrained, calls merge_and_unload() to fold the adapter
    into the base, and save_pretrained(out_dir, safe_serialization=True) so out_dir is a plain
    Safetensors model directory ready to upload to S3. Returns out_dir.
    """
    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    base = AutoModelForSeq2SeqLM.from_pretrained(base_model)
    merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
    merged.save_pretrained(out_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(base_model).save_pretrained(out_dir)
    return out_dir


def upload_merged_summarizer_to_s3(local_dir: str, bucket: str, prefix: str, region: str = "us-east-1") -> str:
    """Upload the merged Safetensors directory to S3 for the Bedrock import job. Returns the s3:// URI.

    Custom Model Import reads the model data from S3, not from local disk, so the merged output of
    merge_summarizer_for_bedrock has to land in the bucket before import_summarizer_to_bedrock runs.
    """
    import os

    s3 = boto3.client("s3", region_name=region)
    for name in os.listdir(local_dir):
        s3.upload_file(os.path.join(local_dir, name), bucket, f"{prefix.rstrip('/')}/{name}")
    return f"s3://{bucket}/{prefix.rstrip('/')}/"


def import_summarizer_to_bedrock(
    s3_uri: str, role_arn: str, model_name: str, region: str = "us-east-1"
) -> str:
    """Run a Bedrock Custom Model Import job for the merged summarizer weights.

    FLAN-T5 is a Flan encoder-decoder, a supported import architecture. role_arn needs least-privilege
    S3 read access to the s3_uri prefix. Returns the import job ARN; the imported model ARN is read
    from the completed job (bedrock_summarize takes that ARN as model_arn).
    """
    bedrock = boto3.client("bedrock", region_name=region)
    resp = bedrock.create_model_import_job(
        jobName=f"{model_name}-import",
        importedModelName=model_name,
        roleArn=role_arn,
        modelDataSource={"s3DataSource": {"s3Uri": s3_uri}},
    )
    return resp["jobArn"]


def bedrock_summarize(text: str, model_arn: str, region: str = "us-east-1") -> str:
    """Summarize text with the imported Bedrock summarizer. Same summarize(text) -> str contract.

    Calls bedrock-runtime invoke_model against the imported model ARN, the same on-demand model API
    the chat path already uses.
    """
    rt = boto3.client("bedrock-runtime", region_name=region)
    resp = rt.invoke_model(
        modelId=model_arn,
        body=json.dumps({"prompt": SUMM_PREFIX + text, "max_tokens": 64}),
    )
    return json.loads(resp["body"].read())["outputs"][0]["text"]


def deploy_classifier_to_sagemaker(
    merged_dir_s3: str,
    role_arn: str,
    endpoint_name: str,
    region: str = "us-east-1",
    instance_type: str = "ml.m5.large",
) -> str:
    """Deploy the encoder classifier to a SageMaker real-time endpoint.

    The bare encoder + head is NOT a Bedrock-importable architecture, so it is served from a managed
    SageMaker endpoint instead. Builds the Hugging Face inference image via ModelBuilder (the
    sagemaker SDK v3 deploy path; v3 removed the classic HuggingFaceModel class with no back-compat
    shim - the SDK's own docs point here now) and calls .build() then .deploy(). Returns endpoint_name.
    """
    from sagemaker.core import image_uris
    from sagemaker.serve import ModelBuilder

    inference_image = image_uris.retrieve(
        framework="huggingface",
        region=region,
        version="4.49",
        base_framework_version="pytorch2.6",
        py_version="py312",
        image_scope="inference",
        instance_type=instance_type,
    )
    model_builder = ModelBuilder(
        image_uri=inference_image,
        s3_model_data_url=merged_dir_s3,
        role_arn=role_arn,
        instance_type=instance_type,
    )
    model_builder.build()
    model_builder.deploy(initial_instance_count=1, instance_type=instance_type, endpoint_name=endpoint_name)
    return endpoint_name


def sagemaker_classify(
    text: str, endpoint_name: str, labels: list, region: str = "us-east-1"
) -> tuple[str, float]:
    """Classify text with the SageMaker classifier endpoint. Same classify(text) -> (label, confidence).

    Calls sagemaker-runtime invoke_endpoint; the HF DLC text-classification handler returns a list of
    {"label", "score"} dicts, so this maps the top-scoring entry to (label, confidence).
    """
    rt = boto3.client("sagemaker-runtime", region_name=region)
    resp = rt.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType="application/json",
        Body=json.dumps({"inputs": text}),
    )
    preds = json.loads(resp["Body"].read())
    top = max(preds, key=lambda p: p["score"])
    return top["label"], float(top["score"])


def serving_backend() -> str:
    """Which backend specialist_tools should call: "local" (the on-laptop specialists) or "aws"
    (the Bedrock summarizer + SageMaker classifier), read from config.specialist_backend.
    """
    return get_settings().specialist_backend
