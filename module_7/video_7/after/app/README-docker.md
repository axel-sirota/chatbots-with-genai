---
title: MedAssist
emoji: 🩺
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
suggested_hardware: cpu-upgrade
pinned: false
---

# MedAssist (Docker Space variant)

This is the Docker Space variant of MedAssist (Module 7 video 7, the escape hatch). It serves the
EXACT same app as the managed Gradio Space, but the Space build runs the `Dockerfile` instead of the
managed Gradio runtime, which gives full control over system packages and server setup.

To deploy MedAssist as a Docker Space, use THIS frontmatter as the Space `README.md` (it replaces the
`sdk: gradio` block from the main README):

  - `sdk: docker` selects the Dockerfile build instead of the managed Gradio runtime;
  - `app_port: 7860` is the port the container serves on (the HF Docker Space default);
  - there is no `sdk_version`/`app_file` here: the `Dockerfile` defines the build and the entry command
    (`python app.py`), and the container binds Gradio to 0.0.0.0:7860.

Everything else is identical to the Gradio SDK Space: the same `medassist` package, the same pinned
`requirements.txt`, the same env-based Secrets, the same ephemeral-filesystem rebuild-on-start, and the
same per-session isolation. The bot's brain is unchanged.

## Build it locally (optional manual check)

```
cd reference_app/module7
docker build -t medassist-space .
docker run --rm -p 7860:7860 -e OPENAI_API_KEY=... -e SERPER_API_KEY=... medassist-space
# then open http://localhost:7860
```

Source: Docker Spaces (https://huggingface.co/docs/hub/spaces-sdks-docker); Deploying Gradio with
Docker (https://www.gradio.app/guides/deploying-gradio-with-docker).
