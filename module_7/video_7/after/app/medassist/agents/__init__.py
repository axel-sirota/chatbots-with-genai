"""medassist.agents - the Module 6 two-agent split.

Module 6 takes the ONE integrated agent of Modules 4 and 5 (medassist.agent.medassist.build_medassist)
and splits the deep-research work off into a SECOND agent. This package holds the two-agent machinery:

  struggle_probe.py  - the felt-pain measure (v2): run a deep question through the single agent and
                        record steps / latency / context growth so the split is motivated, not assumed.
  contract.py        - the typed handoff boundary (v3, v7): ResearchRequest in, ResearchBrief out,
                        both Pydantic v2 models, so the two agents exchange typed data, not loose prose.
  researcher.py      - the standalone RESEARCHER sub-agent (v4): its own create_react_agent over web
                        search + remote RAG that returns a synthesized, cited ResearchBrief.
  medassist.py       - the conversational CHATBOT (v5): the inherited integrated agent given ONE extra
                        tool, delegate_to_researcher, so it calls the researcher only when needed and
                        folds the returned brief into its reply (the researcher runs stateless per call,
                        so the chatbot's context stays light).
  delegate_policy.py - the delegation trigger (v6): should_delegate decides answer-direct vs delegate,
                        so simple chats are not slowed.
  researcher_guard.py- timeout + research budget + fallback around the researcher (v8): the chatbot
                        never hangs or crashes when the researcher is slow, expensive, or fails.

The chatbot is the inherited integrated agent; the researcher is the new sub-agent. The cross-agent
trace (v9) lives in observability.trace; the two-agent scorecard (v10) lives in eval / app.
"""
