"""boto3 client construction, shared between api.py (POST /documents, which
uploads straight to S3) and worker.py (which fetches from S3 and polls
SQS). Both need the identical LocalStack-vs-real-AWS branching - previously
only worker.py needed it at all, since api.py had no reason to talk to AWS
before Phase 2 added a direct-upload endpoint.
"""
import boto3

from app.config import settings


def _common_kwargs() -> dict:
    kwargs = {"region_name": settings.aws_region}
    if settings.use_localstack:
        kwargs.update(
            endpoint_url=settings.aws_endpoint_url,
            aws_access_key_id=settings.aws_access_key_id or "test",
            aws_secret_access_key=settings.aws_secret_access_key or "test",
        )
    return kwargs


def build_s3_client():
    return boto3.client("s3", **_common_kwargs())


def build_sqs_client():
    return boto3.client("sqs", **_common_kwargs())
