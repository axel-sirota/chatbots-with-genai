# Dockerfile - packages MedAssist as a container image for AWS ECS Fargate (Module 8, video 2).
#
# This is the SAME Gradio MedAssist app that has run on the laptop since Module 1; Module 8 only
# packages it so it can run on ECS Fargate behind an Application Load Balancer. The bot's brain (the
# two-agent chatbot + researcher, RAG, memory, guardrails, observability) is unchanged - the image
# just carries the medassist package and the app.py entry point and serves them.
#
# Unlike the Module 7 Hugging Face Docker Space variant, this image targets a plain ECS Fargate task:
#   - it binds Gradio to 0.0.0.0 on port 7860 (the container port the ECS task definition maps and the
#     ALB target group sends traffic to);
#   - secrets are NOT baked in - on ECS they are injected as environment variables from Secrets
#     Manager via the task execution role (terraform/secrets.tf + iam.tf, video 7), so the image stays
#     secret-free and reproducible;
#   - the corpus is NOT copied into the image - it is referenced from assets/ (mounted or rebuilt on
#     start), so the image does not carry large data.
#
# Pattern validated against gradio.app "Deploying Gradio With Docker" and the AWS ECS task definition
# port-mapping/health-check docs (2026-06-25).

FROM python:3.12-slim

# A non-root runtime user (least privilege inside the container; ECS does not require root).
RUN useradd --create-home --uid 1000 appuser

WORKDIR /app

# Install the exact, pinned dependencies first for better layer caching.
COPY requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy the app: the entry point and the medassist package. The corpus (assets/) is intentionally NOT
# copied - it is mounted or rebuilt on start, so the image carries code only, never bulk data.
COPY app.py app.py
COPY medassist medassist

# Drop to the non-root user for the running process.
RUN chown -R appuser:appuser /app
USER appuser

# Gradio must bind to 0.0.0.0 so the ECS task is reachable from the ALB target group; 7860 is the
# container port the task definition maps and the ALB forwards to.
ENV GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    PYTHONUNBUFFERED=1
EXPOSE 7860

# Serve the same app. app.py launch() rebuilds the (ephemeral) index, then serves demo on 0.0.0.0:7860.
CMD ["python", "app.py"]
