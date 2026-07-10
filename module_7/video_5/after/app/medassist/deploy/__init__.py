"""medassist.deploy - Module 7 deploy-discipline helpers (packaging, not the bot's brain).

These modules wrap the inherited MedAssist app for a Hugging Face Space; they never change the bot's
reasoning. They handle the realities of a hosted, public, multi-user, ephemeral-filesystem deploy:
startup index rebuild on the wiped filesystem (startup), per-session isolation and queue concurrency
(session), and a probe runner that can target the live Space URL (probe_runner).
"""
