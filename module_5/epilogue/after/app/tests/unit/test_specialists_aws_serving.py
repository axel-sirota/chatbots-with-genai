"""Unit test for serving the specialists inside AWS (Module 5 epilogue: specialists-aws).

VE.1 / VE.2 / VE.3: aws_serving.py merges the summarizer LoRA into a base and calls the imported
Bedrock model via invoke_model; the classifier (not a Bedrock-importable architecture) is called via
a SageMaker endpoint invoke_endpoint; specialist_tools' summarize/classify branch on
aws_serving.serving_backend() so the agent uses the in-account backends on "aws" and the local LoRA
specialists on "local", with no change to the @tool name/description/args_schema. boto3 and the
SageMaker client are MOCKED throughout so there is no live AWS call.
"""

from __future__ import annotations

import json
import os
from unittest.mock import MagicMock, patch

from medassist.agent import medassist as medassist_agent
from medassist.specialists import aws_serving
from medassist.specialists import classifier as classifier_mod
from medassist.specialists import summarizer as summarizer_mod


def test_serving_backend_reads_config():
    """VE.3: serving_backend() reads config.specialist_backend, defaulting to 'local'."""
    os.environ.pop("MEDASSIST_SPECIALIST_BACKEND", None)
    assert aws_serving.serving_backend() == "local"

    os.environ["MEDASSIST_SPECIALIST_BACKEND"] = "aws"
    try:
        assert aws_serving.serving_backend() == "aws"
    finally:
        os.environ.pop("MEDASSIST_SPECIALIST_BACKEND", None)


def test_upload_merged_summarizer_to_s3_uploads_each_file():
    """VE.1: upload_merged_summarizer_to_s3 uploads every file in the merged dir and returns the s3:// URI."""
    import tempfile

    fake_s3 = MagicMock()
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("config.json", "model.safetensors"):
            open(f"{tmp}/{name}", "w").close()

        with patch("boto3.client", return_value=fake_s3) as client:
            uri = aws_serving.upload_merged_summarizer_to_s3(tmp, "my-bucket", "medassist/summarizer-merged")

    client.assert_called_once_with("s3", region_name="us-east-1")
    assert fake_s3.upload_file.call_count == 2
    assert uri == "s3://my-bucket/medassist/summarizer-merged/"


def test_import_summarizer_to_bedrock_calls_create_model_import_job():
    """VE.1: import_summarizer_to_bedrock calls bedrock create_model_import_job and returns the job arn."""
    fake_bedrock = MagicMock()
    fake_bedrock.create_model_import_job.return_value = {"jobArn": "arn:aws:bedrock:job/abc"}

    with patch("boto3.client", return_value=fake_bedrock) as client:
        job_arn = aws_serving.import_summarizer_to_bedrock(
            "s3://bucket/prefix/", "arn:aws:iam::123:role/import-role", "medassist-summarizer"
        )

    client.assert_called_once_with("bedrock", region_name="us-east-1")
    fake_bedrock.create_model_import_job.assert_called_once()
    kwargs = fake_bedrock.create_model_import_job.call_args.kwargs
    assert kwargs["roleArn"] == "arn:aws:iam::123:role/import-role"
    assert kwargs["modelDataSource"] == {"s3DataSource": {"s3Uri": "s3://bucket/prefix/"}}
    assert job_arn == "arn:aws:bedrock:job/abc"


def test_bedrock_summarize_calls_invoke_model_and_parses_output():
    """VE.1: bedrock_summarize calls bedrock-runtime invoke_model and returns the summary string."""
    fake_rt = MagicMock()
    fake_body = MagicMock()
    fake_body.read.return_value = json.dumps({"outputs": [{"text": "a short faithful summary"}]}).encode()
    fake_rt.invoke_model.return_value = {"body": fake_body}

    with patch("boto3.client", return_value=fake_rt) as client:
        out = aws_serving.bedrock_summarize("a long passage", "arn:aws:bedrock:imported-model/xyz")

    client.assert_called_once_with("bedrock-runtime", region_name="us-east-1")
    fake_rt.invoke_model.assert_called_once()
    assert fake_rt.invoke_model.call_args.kwargs["modelId"] == "arn:aws:bedrock:imported-model/xyz"
    assert out == "a short faithful summary"


def test_deploy_classifier_to_sagemaker_calls_deploy():
    """VE.2: deploy_classifier_to_sagemaker builds via ModelBuilder (sagemaker SDK v3) and calls
    .build() then .deploy(), returns the endpoint name."""
    fake_builder = MagicMock()
    with (
        patch("sagemaker.core.image_uris.retrieve", return_value="123.dkr.ecr.us-east-1.amazonaws.com/hf:4.49") as retrieve,
        patch("sagemaker.serve.ModelBuilder", return_value=fake_builder) as model_builder_cls,
    ):
        endpoint = aws_serving.deploy_classifier_to_sagemaker(
            "s3://bucket/classifier-merged/", "arn:aws:iam::123:role/sm-role", "medassist-classifier"
        )

    retrieve.assert_called_once()
    model_builder_cls.assert_called_once()
    fake_builder.build.assert_called_once()
    fake_builder.deploy.assert_called_once()
    assert fake_builder.deploy.call_args.kwargs["endpoint_name"] == "medassist-classifier"
    assert endpoint == "medassist-classifier"


def test_sagemaker_classify_calls_invoke_endpoint_and_parses_top_label():
    """VE.2: sagemaker_classify calls sagemaker-runtime invoke_endpoint and returns (label, confidence)."""
    fake_rt = MagicMock()
    fake_body = MagicMock()
    fake_body.read.return_value = json.dumps(
        [{"label": "remote", "score": 0.82}, {"label": "local", "score": 0.11}]
    ).encode()
    fake_rt.invoke_endpoint.return_value = {"Body": fake_body}

    with patch("boto3.client", return_value=fake_rt) as client:
        label, confidence = aws_serving.sagemaker_classify(
            "what is a normal heart rate?", "medassist-classifier", ["local", "remote", "web"]
        )

    client.assert_called_once_with("sagemaker-runtime", region_name="us-east-1")
    assert label == "remote"
    assert confidence == 0.82


def test_specialist_tools_uses_aws_backend_when_selected():
    """VE.3: with the backend set to 'aws', summarize/classify call the in-account backends, not local."""
    os.environ["MEDASSIST_SPECIALIST_BACKEND"] = "aws"
    os.environ["MEDASSIST_BEDROCK_SUMMARIZER_ARN"] = "arn:aws:bedrock:imported-model/xyz"
    os.environ["MEDASSIST_SAGEMAKER_CLASSIFIER_ENDPOINT"] = "medassist-classifier"
    try:
        tools = medassist_agent.specialist_tools("summ_dir", "clf_dir")
        summarize_tool = {t.name: t for t in tools}["summarize"]
        classify_tool = {t.name: t for t in tools}["classify"]

        with patch.object(aws_serving, "bedrock_summarize", return_value="aws summary") as bs:
            out = summarize_tool.invoke({"text": "a long passage"})
        assert out == "aws summary"
        bs.assert_called_once()

        with patch.object(aws_serving, "sagemaker_classify", return_value=("remote", 0.9)) as sc:
            out2 = classify_tool.invoke({"text": "what is a normal heart rate?"})
        assert "label=remote" in out2 and "confidence=0.90" in out2
        sc.assert_called_once()
    finally:
        os.environ.pop("MEDASSIST_SPECIALIST_BACKEND", None)
        os.environ.pop("MEDASSIST_BEDROCK_SUMMARIZER_ARN", None)
        os.environ.pop("MEDASSIST_SAGEMAKER_CLASSIFIER_ENDPOINT", None)


def test_specialist_tools_still_uses_local_backend_by_default():
    """VE.3: with no backend override, summarize/classify keep calling the local LoRA specialists."""
    os.environ.pop("MEDASSIST_SPECIALIST_BACKEND", None)
    tools = medassist_agent.specialist_tools("summ_dir", "clf_dir")
    summarize_tool = {t.name: t for t in tools}["summarize"]
    classify_tool = {t.name: t for t in tools}["classify"]

    with patch.object(summarizer_mod, "summarize", return_value="local summary") as s:
        out = summarize_tool.invoke({"text": "a long passage"})
    assert out == "local summary"
    s.assert_called_once()

    with patch.object(classifier_mod, "classify", return_value=("local", 0.7)) as c:
        out2 = classify_tool.invoke({"text": "what does my upload say?"})
    assert "label=local" in out2
    c.assert_called_once()
