# Dockerfile - the Docker Space variant of MedAssist (Module 7 video 7, the escape hatch).
#
# When the managed Gradio runtime is too limiting (custom system packages, a specific server setup),
# a Hugging Face Space can be built from a Dockerfile instead (sdk: docker). This builds the SAME
# MedAssist app from a Python base, installs the pinned requirements, and serves the Gradio app on
# 0.0.0.0:7860 - the Space app_port. The bot's brain is unchanged; only the runtime packaging differs.
#
# Pattern validated against the HF Docker Spaces docs (2026-06-24):
#   - the container must listen on app_port (default 7860);
#   - run as a non-root user with uid 1000, writing under that user's home;
#   - use --chown=user on COPY so the files are owned by the runtime user.

FROM python:3.12-slim

# Run as a non-root user (HF Docker Spaces run with uid 1000). Files written at runtime go under $HOME.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

WORKDIR $HOME/app

# Install the exact, pinned dependencies first (better layer caching). --chown keeps files user-owned.
COPY --chown=user requirements.txt requirements.txt
RUN pip install --no-cache-dir --user -r requirements.txt

# Copy the app: the Space entry point and the medassist package (the corpus is NOT copied; it is
# mounted or rebuilt on start - the filesystem is ephemeral, video 5).
COPY --chown=user app.py app.py
COPY --chown=user medassist medassist

# Gradio must bind to 0.0.0.0 on the Space app_port so the platform can route to it.
ENV GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860
EXPOSE 7860

# Serve the same app. app.py launch() rebuilds the ephemeral index, then serves demo on 0.0.0.0:7860.
CMD ["python", "app.py"]
