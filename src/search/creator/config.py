"""
Run-time configuration for the Explorer and SDG Creator agents.

The defaults reproduce the behaviour described in the paper.  Every flag that
is switched off corresponds to one ablation in the experiment plan.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class ExplorerConfig:
    """
    Switches and budgets for :func:`search.creator.explorer.create_agent`.

    Attributes
    ----------
    enable_rephrase:
        When ``False`` the user description is used verbatim.
    enable_semantic:
        When ``False`` the semantic-type analysis node is skipped.
    enable_enrichment:
        When ``False`` the web-based knowledge enrichment node is skipped.
    enable_auto_answer:
        When ``False`` every question is routed to the human/oracle (no web look-ups).
    enable_questions:
        When ``False`` the graph ends after the reasoning/validation step.
    always_ask:
        When ``True`` questions are generated even if validation judged the analysis complete.
        Needed for controlled question-budget experiments.
    max_questions:
        Upper bound on the number of questions kept after ranking (``None`` = unbounded).
    max_planning_rounds / max_semantic_rounds:
        Maximum tool rounds before the node is forced to summarise.
    max_tool_rounds:
        Maximum tool rounds inside the web-enabled nodes (enrichment, auto-answer).
    max_semantic_tables:
        Maximum number of tables offered to the semantic analysis node.
    recursion_limit:
        LangGraph recursion limit for one run.
    """

    enable_rephrase: bool = True
    enable_semantic: bool = True
    enable_enrichment: bool = True
    enable_auto_answer: bool = True
    enable_questions: bool = True
    always_ask: bool = False
    max_questions: int | None = None
    max_planning_rounds: int = 12
    max_semantic_rounds: int = 6
    max_tool_rounds: int = 3
    max_semantic_tables: int = 10
    recursion_limit: int = 200


@dataclass(frozen=True)
class CreatorConfig:
    """
    Switches and budgets for :func:`search.creator.sdg_creator.create_sdg_creator`.

    Attributes
    ----------
    max_retries:
        Maximum number of fix cycles (``R`` in the paper).
    enable_critic:
        When ``False`` the LLM critic is skipped; Docker errors are used directly as fix instructions.
    enable_docker:
        When ``False`` the files are written but no container is built or run.
    use_domain_knowledge:
        When ``False`` answered questions are withheld from every prompt.
    max_plan_attempts:
        Number of attempts to obtain a parsable generation plan.
    docker_base_image:
        Base image for the validation container.  Override with ``SDG_DOCKER_BASE_IMAGE``.
    docker_timeout:
        Timeout (seconds) for Docker API calls.
    """

    max_retries: int = 2
    enable_critic: bool = True
    enable_docker: bool = True
    use_domain_knowledge: bool = True
    max_plan_attempts: int = 2
    docker_base_image: str = os.environ.get("SDG_DOCKER_BASE_IMAGE", "registry.access.redhat.com/ubi10/python-312-minimal:latest")
    docker_timeout: int = 900
