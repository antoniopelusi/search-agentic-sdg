"""
LangGraph agent for dataset analysis and question-driven knowledge acquisition (the "Explorer").

Pipeline
--------
rephrase -> planner <-> db tools -> semantic_analysis <-> semantic tools -> reasoning (+ validation)
         -> [knowledge_enrichment] -> user_interaction (question generation + ranking)
         -> { auto_answer | present_question (human interrupt) } -> assess_response (re-rank) -> ...

Design notes
------------
* Tools are split into three disjoint sets (database, semantic, knowledge).  Web-enabled nodes
  (enrichment, auto-answer) run on a *fresh* message context so raw rows seen by the database
  tools never enter their prompts.
* Every tool-using node has a bounded number of tool rounds and a no-tools fallback, so no node
  can loop forever.
* Human questions use LangGraph's ``interrupt``; the graph is compiled with a checkpointer so the
  run can be resumed with the answer (``Command(resume=...)``).
* Questions carry a stable ``id``; ``priority`` may change when questions are re-ranked.
* All behavioural switches live in :class:`~search.creator.config.ExplorerConfig` (used for ablations).
"""

from __future__ import annotations

import functools
import json
import logging
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_litellm import ChatLiteLLM
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, MessagesState, StateGraph
from langgraph.types import Command, interrupt

from .config import ExplorerConfig
from .datamodel import ExplorerResult
from .instrumentation import RunRecorder
from .tools import create_database_tools, create_knowledge_tools, create_semantic_tools
from .utils import extract_json

logger = logging.getLogger(__name__)

SKIP = "skip"
"""Answer value that resolves a question without recording an answer."""

AnswerProvider = Callable[[dict[str, Any]], "str | None"]
"""Callable receiving the question payload and returning the answer text (``None``/``"skip"`` to skip)."""


class AgentState(MessagesState):
    """State for the dataset analysis agent."""

    user_description: str
    rephrased_description: str | None
    database_info: dict | None
    pathway_actors: dict | None
    analysis_complete: bool
    user_questions: list | None  # ranked question dicts (each has a stable "id")
    current_question: dict | None  # current top-priority unresolved question
    answered_questions: list  # [{"question": dict, "answer": str, "source": "user"|"auto"}]
    questions_remaining: int
    # --- bookkeeping -------------------------------------------------------
    pending_answer: dict | None  # {"text": str, "source": "user"|"auto"|"skipped"}
    resolved_ids: list  # ids of answered or skipped questions
    auto_failed_ids: list  # ids for which auto-answer failed (these go to the human)
    auto_answer_failures: list  # [{"id": int, "reason": "declined"|"format_error"}]
    planning_rounds: int
    semantic_rounds: int
    semantic_started: bool


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def _text(message: BaseMessage) -> str:
    """Return the plain text of a message, flattening content blocks."""
    content = message.content
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "".join(parts)


def _after(text: str, sentinel: str) -> str:
    """Return the text after ``sentinel`` if present, else the whole text."""
    return text.split(sentinel, 1)[1].strip() if sentinel in text else text.strip()


def _has_tool_calls(message: BaseMessage) -> bool:
    return isinstance(message, AIMessage) and bool(message.tool_calls)


def _execute_tool_calls(message: AIMessage, tools_by_name: dict[str, BaseTool]) -> list[ToolMessage]:
    """Execute the tool calls of ``message``; failures become error ``ToolMessage``s."""
    results: list[ToolMessage] = []
    for call in message.tool_calls:
        name, args, call_id = call["name"], call.get("args", {}), call.get("id") or str(uuid.uuid4())
        tool = tools_by_name.get(name)
        if tool is None:
            content = json.dumps({"error": f"Unknown tool '{name}'"})
        else:
            try:
                output = tool.invoke(args)
                content = output if isinstance(output, str) else json.dumps(output, default=str)
            except Exception as exc:  # noqa: BLE001 - tool misuse by the LLM must not crash the run
                content = json.dumps({"error": str(exc)})
        results.append(ToolMessage(content=content, tool_call_id=call_id, name=name))
    return results


def _tool_loop(bound_llm: Any, plain_llm: Any, tools_by_name: dict[str, BaseTool], messages: list[BaseMessage], max_rounds: int) -> tuple[AIMessage, list[BaseMessage]]:
    """
    Run an LLM <-> tools loop for at most ``max_rounds`` tool rounds.

    Returns the final tool-free AI message and every message produced (to be appended to the state).
    """
    convo = list(messages)
    produced: list[BaseMessage] = []
    rounds_left = max(1, max_rounds)
    while True:
        response = bound_llm.invoke(convo)
        produced.append(response)
        convo.append(response)
        if not _has_tool_calls(response):
            return response, produced
        tool_messages = _execute_tool_calls(response, tools_by_name)  # type: ignore[arg-type]
        produced += tool_messages
        convo += tool_messages
        rounds_left -= 1
        if rounds_left <= 0:
            break
    nudge = HumanMessage(content="The tool budget is exhausted. Do NOT call tools. Give your final answer now, following the required output format.")
    # Close any dangling tool calls with error ToolMessages so the recorded history stays
    # well-formed (an AIMessage with tool_calls must be followed by matching ToolMessages).
    if _has_tool_calls(response):
        stubs = [
            ToolMessage(content=json.dumps({"error": "tool budget exhausted; call not executed"}), tool_call_id=call.get("id") or str(uuid.uuid4()), name=call["name"])
            for call in response.tool_calls
        ]
        produced += stubs
        convo += stubs
    produced.append(nudge)
    convo.append(nudge)
    final = plain_llm.invoke(convo)
    produced.append(final)
    return final, produced


def _parse_verdict(text: str) -> bool:
    """Interpret the validator reply: True when the analysis is judged complete."""
    upper = text.strip().upper()
    if upper.startswith("INCOMPLETE"):
        return False
    if upper.startswith("COMPLETE"):
        return True
    return "COMPLETE" in upper and "INCOMPLETE" not in upper


def _normalise_question(raw: dict[str, Any], qid: int) -> dict[str, Any]:
    """Coerce an LLM-produced question dict into the shape expected by ``RankedQuestion``."""
    qtype = raw.get("type") if raw.get("type") in ("metadata", "domain_expert") else "domain_expert"
    try:
        priority = max(1, int(raw.get("priority", 99)))
    except (TypeError, ValueError):
        priority = 99
    return {
        "id": qid,
        "priority": priority,
        "text": str(raw.get("text", "")).strip(),
        "can_auto_answer": bool(raw.get("can_auto_answer", False)) and qtype == "metadata",
        "type": qtype,
        "search_hint": str(raw.get("search_hint", "") or ""),
    }


def _default_answer_provider(payload: dict[str, Any]) -> str | None:
    """Ask the question on the terminal."""
    print("\n" + "=" * 80)
    print(f"Question {payload.get('id')} (priority {payload.get('priority')}, {payload.get('remaining')} remaining)")
    print("=" * 80)
    print(f"\n{payload.get('text')}\n")
    print("Your answer (or type 'skip' to skip this question):")
    return input("> ")


# ----------------------------------------------------------------------------
# Graph factory
# ----------------------------------------------------------------------------


def create_agent(
    db_path: str | Path,
    model: str,
    api_base: str,
    config: ExplorerConfig | None = None,
    recorder: RunRecorder | None = None,
    llm: Any | None = None,
):
    """
    Create the Explorer graph.

    Args:
        db_path: Path to the data source (SQLite file, CSV, JSON or JSONL).
        model: LiteLLM model string.
        api_base: Base URL of the LiteLLM endpoint.
        config: Behavioural switches/budgets (defaults reproduce the paper).
        recorder: Optional run recorder; node names are attributed to its statistics.
        llm: Optional pre-built chat model (used by tests); ``model``/``api_base`` are then ignored.

    Returns:
        Compiled LangGraph graph with an in-memory checkpointer.
    """
    cfg = config or ExplorerConfig()

    # llm: base LLM without tools (text generation / reasoning)
    # llm_with_*_tools: LLM bound to one disjoint toolset
    llm = llm if llm is not None else ChatLiteLLM(model=model, api_base=api_base)

    db_tools = create_database_tools(db_path)
    semantic_tools = create_semantic_tools(db_path)
    knowledge_tools = create_knowledge_tools()
    db_by_name = {t.name: t for t in db_tools}
    semantic_by_name = {t.name: t for t in semantic_tools}
    knowledge_by_name = {t.name: t for t in knowledge_tools}

    llm_with_db_tools = llm.bind_tools(db_tools)
    llm_with_semantic_tools = llm.bind_tools(semantic_tools)
    llm_with_knowledge_tools = llm.bind_tools(knowledge_tools)

    # ============================================================================
    # LLM USAGE STRATEGY
    # NODE                      | LLM TYPE                 | REASON
    # agent_node                | llm                      | Simple text rephrasing
    # planning_node             | llm_with_db_tools        | Schema exploration
    # tools / semantic_tools    | N/A                      | Execute tools
    # semantic_analysis_node    | llm_with_semantic_tools  | Data semantic typing
    # reasoning_node            | llm                      | Pathway actor analysis + validation
    # knowledge_enrichment_node | llm_with_knowledge_tools | Web search (fresh context)
    # user_interaction_node     | llm                      | Question generation + ranking
    # auto_answer_node          | llm_with_knowledge_tools | Auto-answer via search (fresh context)
    # present_question_node     | N/A                      | Human interrupt
    # assess_response_node      | llm                      | Re-ranking
    # ============================================================================

    def instrumented(name: str):
        """Attribute the node's wall time / LLM / tool activity to ``name`` in the recorder."""

        def decorator(fn):
            @functools.wraps(fn)
            def wrapper(state):
                if recorder is None:
                    return fn(state)
                with recorder.node(name):
                    return fn(state)

            return wrapper

        return decorator

    def _list_tables() -> list[str]:
        try:
            result = db_by_name["list_tables"].invoke({})
            return [str(t) for t in result] if isinstance(result, list) else []
        except Exception:  # noqa: BLE001
            return []

    # ------------------------------------------------------------------ rephrase
    @instrumented("agent")
    def agent_node(state: AgentState) -> dict[str, Any]:
        """Rephrase the user description. LLM TYPE: llm (no tools)."""
        logger.info("AGENT NODE: rephrasing")
        user_desc = state["user_description"]

        if not cfg.enable_rephrase:
            return {"rephrased_description": user_desc}

        system_message = SystemMessage(
            content="""You are a data analyst assistant. Your task is to take a user's
            description of a dataset and rephrase it into a more concise, information-efficient
            version that captures the key aspects of the data structure.
            
            Focus on:
            - Main entities and their relationships
            - Key data types and structures
            - Primary use cases or domain
            - Essential characteristics
            
            Be concise but preserve all critical information.
            
            IMPORTANT: Do NOT use any tools. Just rephrase the description directly."""
        )
        user_message = HumanMessage(content=f"Please rephrase this dataset description to be more information-efficient:\n\n{user_desc}")

        response = llm.invoke([system_message, user_message])
        rephrased = _text(response).strip() or user_desc
        logger.info("Rephrased (%d -> %d chars)", len(user_desc), len(rephrased))
        return {"messages": [system_message, user_message, response], "rephrased_description": rephrased}

    # ------------------------------------------------------------------ planner
    @instrumented("planner")
    def planning_node(state: AgentState) -> dict[str, Any]:
        """Explore the database with tools. LLM TYPE: llm_with_db_tools."""
        rounds = state.get("planning_rounds", 0)
        logger.info("PLANNING NODE: round %d", rounds + 1)

        new_messages: list[BaseMessage] = []
        if rounds == 0:
            new_messages.append(
                SystemMessage(
                    content="""You are a database analysis planner. Based on the rephrased dataset
                description, you need to plan what information to extract from the database.
                
                You have access to these DATABASE tools:
                - get_schema: Get database schema (all tables or specific table)
                - list_tables: List all tables in the database
                - get_column_types: Get data types for columns in a table
                - preview_data: Preview sample data from a table
                - get_table_statistics: Get statistics about a table
                - execute_query: Execute SQL queries
                - get_column_distinct_values: Get distinct values for a column
                
                IMPORTANT: Focus ONLY on exploring the actual database.
                Do NOT search the web or make assumptions about data you haven't seen.
                
                Your task:
                1. Start by listing tables or getting the overall schema
                2. Based on the rephrased description, identify relevant tables
                3. Examine those tables in detail (schema, statistics, sample data)
                4. Once you have sufficient information, respond with "PLANNING_COMPLETE"
                   followed by a summary of what you learned
                
                Use tools strategically to understand the database structure."""
                )
            )
            new_messages.append(
                HumanMessage(
                    content=f"""Based on this rephrased dataset description, plan and extract
                relevant information from the database:
                
                {state["rephrased_description"]}
                
                Start by exploring the database structure."""
                )
            )

        convo = list(state["messages"]) + new_messages
        if rounds >= cfg.max_planning_rounds:
            nudge = HumanMessage(content='The exploration budget is exhausted. Do NOT call tools. Respond with "PLANNING_COMPLETE" followed by a summary of what you learned.')
            new_messages.append(nudge)
            response = llm.invoke(convo + [nudge])
        else:
            response = llm_with_db_tools.invoke(convo)
        new_messages.append(response)

        update: dict[str, Any] = {"messages": new_messages, "planning_rounds": rounds + 1}
        if not _has_tool_calls(response):
            summary = _after(_text(response), "PLANNING_COMPLETE") or "(no summary produced)"
            tables = _list_tables()
            update["database_info"] = {
                "summary": summary,
                "message_count": len(state["messages"]) + len(new_messages),
                "tables": [{"name": t} for t in tables],
            }
            logger.info("Planning complete: %d tables", len(tables))
        return update

    # ----------------------------------------------------------------- semantic
    @instrumented("semantic_analysis")
    def semantic_analysis_node(state: AgentState) -> dict[str, Any]:
        """Classify column semantic types. LLM TYPE: llm_with_semantic_tools."""
        database_info = state.get("database_info") or {}
        tables = database_info.get("tables", [])[: cfg.max_semantic_tables]
        rounds = state.get("semantic_rounds", 0)
        logger.info("SEMANTIC ANALYSIS NODE: round %d over %d tables", rounds + 1, len(tables))

        new_messages: list[BaseMessage] = []
        if not state.get("semantic_started"):
            new_messages.append(
                SystemMessage(
                    content="""You are an expert at identifying semantic types of database columns.
            
            Use the identify_semantic_types tool to analyze tables and classify each column's
            semantic type (e.g., person_name, date, medical_code, identifier, etc.).
            
            Start with the most important tables (those with many relationships or key entities).
            You can analyze multiple tables, but focus on the most relevant ones first.
            
            After analyzing tables, summarize your findings:
            - Which columns have clear semantic types
            - Which columns remain unclear (marked as None)
            - How semantic types help understand the data model
            
            When you're done analyzing, respond with "SEMANTIC_ANALYSIS_COMPLETE" followed
            by a brief summary of key findings."""
                )
            )
            table_names = [t.get("name", "") for t in tables]
            new_messages.append(
                HumanMessage(
                    content=f"""Analyze semantic types for these database tables:
            
            Tables: {", ".join(table_names)}
            
            Use the identify_semantic_types tool to analyze each table's columns.
            Focus on tables that seem most important for understanding the data model."""
                )
            )

        convo = list(state["messages"]) + new_messages
        if rounds >= cfg.max_semantic_rounds:
            nudge = HumanMessage(content='The analysis budget is exhausted. Do NOT call tools. Respond with "SEMANTIC_ANALYSIS_COMPLETE" followed by a brief summary of key findings.')
            new_messages.append(nudge)
            response = llm.invoke(convo + [nudge])
        else:
            response = llm_with_semantic_tools.invoke(convo)
        new_messages.append(response)

        update: dict[str, Any] = {"messages": new_messages, "semantic_rounds": rounds + 1, "semantic_started": True}
        if not _has_tool_calls(response):
            semantic_types: dict[str, dict[str, str | None]] = {}
            for message in convo:
                if isinstance(message, ToolMessage) and message.name == "identify_semantic_types":
                    try:
                        payload = json.loads(_text(message))
                    except json.JSONDecodeError:
                        continue
                    if isinstance(payload, dict) and "columns" in payload and "table" in payload:
                        semantic_types[str(payload["table"])] = payload["columns"]
            update["database_info"] = {
                **database_info,
                "semantic_analysis": _after(_text(response), "SEMANTIC_ANALYSIS_COMPLETE"),
                "semantic_types": semantic_types,
            }
            logger.info("Semantic analysis complete (%d tables typed)", len(semantic_types))
        return update

    # ---------------------------------------------------------------- reasoning
    @instrumented("reasoning")
    def reasoning_node(state: AgentState) -> dict[str, Any]:
        """Identify pathway actors, then validate the analysis. LLM TYPE: llm (fresh context)."""
        logger.info("REASONING NODE: identifying pathway actors")

        reasoning_system = SystemMessage(
            content="""You are a medical data analyst specializing in patient care pathways.
            
            Based on the database analysis provided, identify the KEY ACTORS (entities) that
            contribute to defining a patient's medical pathway in this dataset.
            
            Actors typically include:
            - Patient (demographics, identifiers)
            - Healthcare providers (doctors, nurses, caregivers)
            - Clinical events (admissions, procedures, diagnoses)
            - Medications and treatments (prescriptions, interventions)
            - Diagnostic results (lab tests, imaging)
            - Care locations (ICU, wards, departments)
            - Administrative entities (insurance, billing)
            
            For each actor you identify:
            1. Name the actor/entity
            2. Describe its role in the patient pathway
            3. Identify which database tables represent this actor
            4. Explain how it connects to other actors
            
            Provide your analysis in a structured format with clear sections for each actor.
            Focus on entities that directly impact or document the patient's care journey."""
        )

        db_info = state.get("database_info") or {}
        db_summary = db_info.get("summary", "No database analysis available") if db_info else "No database analysis available"
        semantic = db_info.get("semantic_analysis")
        semantic_block = f"\n\n            SEMANTIC COLUMN TYPES:\n            {semantic}" if semantic else ""

        reasoning_user = HumanMessage(
            content=f"""Based on the database analysis summary below, identify and describe
            the key actors/entities that define a patient's medical pathway:
            
            DATABASE ANALYSIS:
            {db_summary}{semantic_block}
            
            Please provide a comprehensive analysis of the pathway actors."""
        )

        response = llm.invoke([reasoning_system, reasoning_user])
        analysis = _text(response)
        pathway_actors: dict[str, Any] = {"analysis": analysis}

        validation_system = SystemMessage(
            content="""You are a quality assurance analyst for medical data analysis.
            
            Your task is to evaluate whether a pathway actor analysis is SUFFICIENT and COMPLETE
            based on the available database information.
            
            Evaluate the analysis against these criteria:
            1. Coverage: Are all major actor types identified? (patients, providers, events, medications, diagnostics, locations)
            2. Completeness: For each actor, is there clear information about role, tables, and connections?
            3. Database alignment: Does the analysis match what's actually in the database?
            4. Gaps: Are there obvious missing actors or incomplete descriptions?
            5. Actionability: Is the analysis detailed enough to understand the patient pathway?
            
            Respond with:
            - "COMPLETE" if the analysis is sufficient and comprehensive
            - "INCOMPLETE: [specific gaps]" if critical information is missing
            
            Be specific about what's missing if incomplete."""
        )
        validation_user = HumanMessage(
            content=f"""Evaluate this pathway actor analysis for completeness:
            
            DATABASE SUMMARY:
            {db_summary}
            
            PATHWAY ACTOR ANALYSIS:
            {analysis or "No analysis generated"}
            
            Is this analysis COMPLETE or INCOMPLETE? Explain your reasoning."""
        )
        validation_response = llm.invoke([validation_system, validation_user])
        feedback = _text(validation_response)
        analysis_complete = _parse_verdict(feedback)
        pathway_actors["validation"] = {"is_complete": analysis_complete, "feedback": feedback}
        pathway_actors["message_count"] = len(state["messages"]) + 6
        logger.info("Validation verdict: %s", "COMPLETE" if analysis_complete else "INCOMPLETE")

        return {
            "messages": [reasoning_system, reasoning_user, response, validation_system, validation_user, validation_response],
            "pathway_actors": pathway_actors,
            "analysis_complete": analysis_complete,
        }

    # --------------------------------------------------------------- enrichment
    @instrumented("knowledge_enrichment")
    def knowledge_enrichment_node(state: AgentState) -> dict[str, Any]:
        """
        Fill knowledge gaps with web search. LLM TYPE: llm_with_knowledge_tools.

        Runs on a FRESH context: database rows seen earlier are never part of the prompt.
        """
        logger.info("KNOWLEDGE ENRICHMENT NODE")
        pathway_actors = dict(state.get("pathway_actors") or {})
        validation = pathway_actors.get("validation", {})
        validation_feedback = validation.get("feedback", "")
        if not validation_feedback:
            return {}

        enrichment_system = SystemMessage(
            content="""You are a knowledge enrichment specialist for medical data analysis.
            
            Based on validation feedback showing gaps in pathway actor analysis, use web search
            to find relevant context and information.
            
            You have access to search_web tool with these engines:
            - duckduckgo: General web search
            - semantic_scholar: Academic papers and research
            - wikipedia: Definitions and concepts
            - google: Official documentation
            
            Guidelines for searching:
            1. Search for SPECIFIC terms/concepts mentioned in validation feedback
            2. Focus on domain knowledge (medical terminology, standards, etc.)
            3. Look for definitions, not database structure assumptions
            4. Prefer authoritative sources (academic, official docs)
            5. Keep searches targeted - 2-3 searches maximum
            
            After gathering information, summarize key findings that help complete the analysis.
            Start your summary with "ENRICHMENT_COMPLETE" followed by the findings."""
        )
        enrichment_user = HumanMessage(
            content=f"""The pathway actor analysis has gaps. Use web search to find relevant context:
            
            VALIDATION FEEDBACK (what's missing):
            {validation_feedback}
            
            CURRENT ANALYSIS:
            {pathway_actors.get("analysis", "No analysis available")[:500]}...
            
            Search for specific terms, concepts, or standards that would help complete this analysis.
            Focus on understanding domain knowledge, not guessing database structure."""
        )

        final, produced = _tool_loop(llm_with_knowledge_tools, llm, knowledge_by_name, [enrichment_system, enrichment_user], cfg.max_tool_rounds)
        enrichment = _after(_text(final), "ENRICHMENT_COMPLETE")
        pathway_actors["enrichment"] = enrichment or None
        logger.info("Enrichment: %d chars", len(enrichment))
        return {"messages": [enrichment_system, enrichment_user, *produced], "pathway_actors": pathway_actors}

    # ------------------------------------------------------ question generation
    @instrumented("user_interaction")
    def user_interaction_node(state: AgentState) -> dict[str, Any]:
        """Generate and rank questions. LLM TYPE: llm (no tools)."""
        logger.info("USER INTERACTION NODE: generating & ranking questions")

        pathway_actors = state.get("pathway_actors") or {}
        validation = pathway_actors.get("validation", {})
        validation_feedback = validation.get("feedback", "No validation feedback available")
        enrichment = pathway_actors.get("enrichment")
        enrichment_block = f"\n\n            EXTERNAL KNOWLEDGE ALREADY GATHERED (do not ask about this again):\n            {enrichment[:500]}" if enrichment else ""

        question_system = SystemMessage(
            content="""You are an expert at crafting and prioritizing questions for domain experts.
            
            Generate 3-5 TARGETED questions to fill gaps in medical pathway analysis, then RANK them.
            
            Question criteria:
            1. Specific and actionable (not generic)
            2. Reference concrete database/pathway aspects
            3. Clear WHY it matters
            4. Can be auto-answered via web search OR needs human expert
            
            For each question, indicate:
            - Priority (1=highest, 5=lowest)
            - Can_auto_answer (true/false) - can this be answered via web search of metadata/concepts?
            - Type: "metadata" (about standards, codes, concepts) or "domain_expert" (needs human knowledge)
            
            Format as JSON array:
            [
              {
                "priority": 1,
                "text": "Question text with context",
                "can_auto_answer": true,
                "type": "metadata",
                "search_hint": "What to search for if auto-answering"
              }
            ]
            
            IMPORTANT: Only mark can_auto_answer=true for questions about:
            - Medical terminology definitions
            - Standard code systems (ICD, CPT)
            - General pathway concepts
            - NOT about specific patient data or database content"""
        )
        question_user = HumanMessage(
            content=f"""Generate and rank questions to fill these gaps:
            
            VALIDATION FEEDBACK:
            {validation_feedback}
            
            DATABASE METADATA (table names, column types - NO patient data):
            {(state.get("database_info") or {}).get("summary", "Limited info")[:300]}{enrichment_block}
            
            Return JSON array of ranked questions."""
        )

        response = llm.invoke([question_system, question_user])

        questions: list[dict[str, Any]] = []
        try:
            data = extract_json(_text(response))
            if isinstance(data, dict):
                data = data.get("questions", [])
            normalised = [_normalise_question(q, 0) for q in data if isinstance(q, dict)]
            normalised = [q for q in normalised if q["text"]]
            normalised.sort(key=lambda q: q["priority"])
            if cfg.max_questions is not None:
                normalised = normalised[: cfg.max_questions]
            questions = [{**q, "id": i} for i, q in enumerate(normalised, 1)]
            logger.info("Parsed %d ranked questions", len(questions))
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to parse questions JSON: %s", exc)

        return {
            "messages": [question_system, question_user, response],
            "user_questions": questions,
            "current_question": questions[0] if questions else None,
            "answered_questions": [],
            "resolved_ids": [],
            "auto_failed_ids": [],
            "pending_answer": None,
            "questions_remaining": len(questions),
        }

    # --------------------------------------------------------------- auto-answer
    @instrumented("auto_answer")
    def auto_answer_node(state: AgentState) -> dict[str, Any]:
        """
        Try to answer a metadata question via web search. LLM TYPE: llm_with_knowledge_tools.

        Runs on a FRESH context.  On failure the question id is recorded so it is sent to the human.
        """
        current_question = state.get("current_question")
        if not current_question:
            return {}
        logger.info("AUTO-ANSWER NODE: question %s", current_question.get("id"))

        auto_answer_system = SystemMessage(
            content="""You are an expert at answering metadata questions about medical databases.
            
            Use web search to find information about:
            - Medical terminology and definitions
            - Standard code systems (ICD, CPT, LOINC, etc.)
            - General pathway concepts
            - Database schema standards
            
            CRITICAL SAFETY RULES:
            1. NEVER search for or include actual patient data
            2. NEVER search for specific database values or records
            3. Only search for general concepts, standards, and terminology
            4. If the question requires actual data, respond with "CANNOT_AUTO_ANSWER"
            
            After searching, provide a concise answer (2-3 paragraphs max).
            Start with "AUTO_ANSWER:" followed by your response."""
        )
        auto_answer_user = HumanMessage(
            content=f"""Question to answer:
            {current_question.get("text", "")}
            
            Search hint: {current_question.get("search_hint", "")}
            
            Use web search to find relevant information. Remember: NO actual patient data!"""
        )

        final, produced = _tool_loop(llm_with_knowledge_tools, llm, knowledge_by_name, [auto_answer_system, auto_answer_user], cfg.max_tool_rounds)
        text = _text(final)

        update: dict[str, Any] = {"messages": [auto_answer_system, auto_answer_user, *produced]}
        if "CANNOT_AUTO_ANSWER" not in text and "AUTO_ANSWER:" in text:
            update["pending_answer"] = {"text": text.split("AUTO_ANSWER:", 1)[1].strip(), "source": "auto"}
            logger.info("Auto-answer produced (%d chars)", len(update["pending_answer"]["text"]))
        else:
            # Distinguish "the model declined (data would be needed)" from "the model answered
            # but ignored the required format": the E4 -auto-answer ablation reads this.
            reason = "declined" if "CANNOT_AUTO_ANSWER" in text else "format_error"
            update["auto_failed_ids"] = [*state.get("auto_failed_ids", []), current_question["id"]]
            update["auto_answer_failures"] = [*state.get("auto_answer_failures", []), {"id": current_question["id"], "reason": reason}]
            logger.info("Auto-answer not possible (%s); routing question to the human", reason)
        return update

    # ----------------------------------------------------------- human question
    @instrumented("present_question")
    def present_question_node(state: AgentState) -> dict[str, Any]:
        """Pause for a human answer (LangGraph ``interrupt``)."""
        current_question = state.get("current_question")
        if not current_question:
            return {}
        logger.info("PRESENT QUESTION NODE: question %s (P%s)", current_question.get("id"), current_question.get("priority"))

        payload = {
            "id": current_question.get("id"),
            "priority": current_question.get("priority"),
            "type": current_question.get("type"),
            "text": current_question.get("text", ""),
            "remaining": state.get("questions_remaining", 0),
        }
        answer = interrupt(payload)

        if answer is None or not str(answer).strip() or str(answer).strip().lower() == SKIP:
            return {"pending_answer": {"text": "", "source": "skipped"}}
        return {"pending_answer": {"text": str(answer).strip(), "source": "user"}}

    # ----------------------------------------------------------- assess/re-rank
    @instrumented("assess_response")
    def assess_response_node(state: AgentState) -> dict[str, Any]:
        """Record the answer, re-rank the remaining questions and select the next one."""
        current_question = state.get("current_question")
        pending = state.get("pending_answer")
        if not current_question or not pending:
            logger.warning("ASSESS RESPONSE NODE: nothing to assess")
            return {"current_question": None, "questions_remaining": 0, "pending_answer": None}

        logger.info("ASSESS RESPONSE NODE: question %s answered by %s", current_question.get("id"), pending["source"])

        answered = list(state.get("answered_questions", []))
        if pending["source"] in ("user", "auto"):
            answered.append({"question": current_question, "answer": pending["text"], "source": pending["source"]})
        resolved = [*state.get("resolved_ids", []), current_question["id"]]

        questions = [dict(q) for q in (state.get("user_questions") or [])]
        remaining = [q for q in questions if q["id"] not in resolved]

        new_messages: list[BaseMessage] = []
        if len(remaining) > 1:
            rerank_system = SystemMessage(
                content="""You are an expert at prioritizing questions based on new information.
                
                Given the questions that have been answered and the remaining questions,
                re-prioritize the remaining questions. Consider:
                1. What gaps still exist in the analysis
                2. Which questions are now more/less important given new info
                3. Which questions might be redundant
                
                Return a JSON array with one entry per remaining question, using the given ids
                and new priorities (1=highest):
                [
                  {"id": 2, "new_priority": 1, "reasoning": "Why this priority changed"}
                ]"""
            )
            answered_summary = "\n".join(f"Q{aq['question'].get('id')}: {aq['answer'][:100]}..." for aq in answered) or "(none)"
            remaining_summary = "\n".join(f"id={q['id']} (P{q['priority']}): {q['text'][:100]}..." for q in remaining)
            rerank_user = HumanMessage(
                content=f"""Re-rank these remaining questions:
                
                ANSWERED SO FAR:
                {answered_summary}
                
                REMAINING QUESTIONS:
                {remaining_summary}
                
                Return JSON array with updated priorities."""
            )
            rerank_response = llm.invoke([rerank_system, rerank_user])
            new_messages += [rerank_system, rerank_user, rerank_response]
            try:
                reranked = extract_json(_text(rerank_response))
                new_priority = {int(r["id"]): max(1, int(r["new_priority"])) for r in reranked if isinstance(r, dict) and "id" in r and "new_priority" in r}
                for q in questions:
                    if q["id"] in new_priority:
                        q["priority"] = new_priority[q["id"]]
            except Exception as exc:  # noqa: BLE001
                logger.error("Failed to parse re-ranking (%s); keeping the original order", exc)
            remaining = [q for q in questions if q["id"] not in resolved]

        remaining.sort(key=lambda q: (q["priority"], q["id"]))
        next_question = remaining[0] if remaining else None
        logger.info("Questions remaining: %d", len(remaining))

        return {
            "messages": new_messages,
            "user_questions": questions,
            "answered_questions": answered,
            "resolved_ids": resolved,
            "pending_answer": None,
            "current_question": next_question,
            "questions_remaining": len(remaining),
        }

    # ------------------------------------------------------------ tool nodes
    @instrumented("tools")
    def tool_node(state: AgentState) -> dict[str, Any]:
        """Execute the database tool calls requested by the planner."""
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        return {"messages": _execute_tool_calls(last, db_by_name)}

    @instrumented("semantic_tools")
    def semantic_tool_node(state: AgentState) -> dict[str, Any]:
        """Execute the semantic tool calls requested by the semantic analysis node."""
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        return {"messages": _execute_tool_calls(last, semantic_by_name)}

    # ------------------------------------------------------------ routing
    def route_after_planner(state: AgentState) -> str:
        if _has_tool_calls(state["messages"][-1]):
            return "tools"
        tables = (state.get("database_info") or {}).get("tables", [])
        return "semantic_analysis" if cfg.enable_semantic and tables else "reasoning"

    def route_after_semantic(state: AgentState) -> str:
        return "semantic_tools" if _has_tool_calls(state["messages"][-1]) else "reasoning"

    def route_after_reasoning(state: AgentState) -> str:
        if not cfg.enable_questions:
            return "end"
        if state.get("analysis_complete", False) and not cfg.always_ask:
            return "end"
        return "enrich" if cfg.enable_enrichment else "questions"

    def route_question(state: AgentState) -> str:
        question = state.get("current_question")
        if not question:
            return "end"
        if cfg.enable_auto_answer and question.get("can_auto_answer") and question["id"] not in state.get("auto_failed_ids", []):
            return "auto_answer"
        return "present_question"

    def route_after_auto_answer(state: AgentState) -> str:
        return "assess_response" if state.get("pending_answer") else "present_question"

    # ------------------------------------------------------------ build graph
    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("planner", planning_node)
    workflow.add_node("tools", tool_node)
    workflow.add_node("semantic_analysis", semantic_analysis_node)
    workflow.add_node("semantic_tools", semantic_tool_node)
    workflow.add_node("reasoning", reasoning_node)
    workflow.add_node("knowledge_enrichment", knowledge_enrichment_node)
    workflow.add_node("user_interaction", user_interaction_node)
    workflow.add_node("auto_answer", auto_answer_node)
    workflow.add_node("present_question", present_question_node)
    workflow.add_node("assess_response", assess_response_node)

    workflow.set_entry_point("agent")
    workflow.add_edge("agent", "planner")
    workflow.add_conditional_edges("planner", route_after_planner, {"tools": "tools", "semantic_analysis": "semantic_analysis", "reasoning": "reasoning"})
    workflow.add_edge("tools", "planner")
    workflow.add_conditional_edges("semantic_analysis", route_after_semantic, {"semantic_tools": "semantic_tools", "reasoning": "reasoning"})
    workflow.add_edge("semantic_tools", "semantic_analysis")
    workflow.add_conditional_edges("reasoning", route_after_reasoning, {"enrich": "knowledge_enrichment", "questions": "user_interaction", "end": END})
    workflow.add_edge("knowledge_enrichment", "user_interaction")
    workflow.add_conditional_edges("user_interaction", route_question, {"auto_answer": "auto_answer", "present_question": "present_question", "end": END})
    workflow.add_conditional_edges("auto_answer", route_after_auto_answer, {"assess_response": "assess_response", "present_question": "present_question"})
    workflow.add_edge("present_question", "assess_response")
    workflow.add_conditional_edges("assess_response", route_question, {"auto_answer": "auto_answer", "present_question": "present_question", "end": END})

    # The checkpointer is required for interrupt()/resume.
    return workflow.compile(checkpointer=MemorySaver())


# ----------------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------------


def run_agent_interactive(
    db_path: str | Path,
    user_description: str,
    model: str,
    api_base: str,
    *,
    config: ExplorerConfig | None = None,
    answer_provider: AnswerProvider | None = None,
    recorder: RunRecorder | None = None,
    llm: Any | None = None,
) -> ExplorerResult:
    """
    Run the Explorer, pausing for every question that needs a human.

    Args:
        db_path: Path to the data source.
        user_description: User's description of the dataset.
        model: LiteLLM model string.
        api_base: Base URL of the LiteLLM endpoint.
        config: Behavioural switches/budgets.
        answer_provider: Callable ``payload -> answer``.  Defaults to a terminal prompt.
            Returning ``None``/``""``/``"skip"`` skips the question.  Experiments pass a scripted
            or oracle provider here so runs need no human.
        recorder: Optional run recorder (tokens, tool calls, search queries).
        llm: Optional pre-built chat model (tests).

    Returns:
        Validated :class:`ExplorerResult`; call ``.to_sdg_input()`` for the Creator input.
    """
    cfg = config or ExplorerConfig()
    provider = answer_provider or _default_answer_provider
    agent = create_agent(db_path, model, api_base, config=cfg, recorder=recorder, llm=llm)

    initial_state: dict[str, Any] = {
        "messages": [],
        "user_description": user_description,
        "rephrased_description": None,
        "database_info": None,
        "pathway_actors": None,
        "analysis_complete": False,
        "user_questions": [],
        "current_question": None,
        "answered_questions": [],
        "questions_remaining": 0,
        "pending_answer": None,
        "resolved_ids": [],
        "auto_failed_ids": [],
        "auto_answer_failures": [],
        "planning_rounds": 0,
        "semantic_rounds": 0,
        "semantic_started": False,
    }
    run_config: dict[str, Any] = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": cfg.recursion_limit}
    if recorder is not None:
        run_config["callbacks"] = [recorder]

    logger.info("Starting explorer run")
    state = agent.invoke(initial_state, run_config)  # type: ignore[arg-type]

    while state.get("__interrupt__"):
        payload = state["__interrupt__"][0].value
        answer = provider(payload)
        logger.info("Question %s answered (%s)", payload.get("id"), "skipped" if not answer or str(answer).strip().lower() == SKIP else "answered")
        state = agent.invoke(Command(resume=answer if answer is not None else SKIP), run_config)  # type: ignore[arg-type]

    logger.info("Explorer run complete")
    return ExplorerResult.model_validate(state)


# Example usage (hardcoded for testing)
if __name__ == "__main__":
    import os

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", datefmt="%H:%M:%S", force=True)

    DB_PATH = "mimic3.db"
    USER_DESCRIPTION = """
    This is a medical database containing information about hospital patients. 
    It includes tables for patient admissions, ICU stays, diagnoses, procedures, 
    lab events, prescriptions, and various other clinical events. The database 
    tracks patient demographics, admission details, diagnosis codes (ICD), 
    procedure codes, laboratory test results, medications prescribed, and 
    caregiver information. It's designed for analyzing patient care patterns, 
    treatment outcomes, and clinical research in intensive care settings.
    """
    model = os.environ["SDG_MODEL"]
    api_base = os.environ["SDG_API_BASE"]

    result = run_agent_interactive(DB_PATH, USER_DESCRIPTION, model, api_base)

    print(f"Rephrased description:\n{result.rephrased_description}")
    if result.database_info:
        print("\nDatabase Analysis Summary:\n" + result.database_info.summary)
    if result.pathway_actors:
        print("\nPathway Actors Analysis:\n" + result.pathway_actors.analysis)
        if result.pathway_actors.validation:
            v = result.pathway_actors.validation
            print(f"\nValidation: {'COMPLETE' if v.is_complete else 'INCOMPLETE'}\n{v.feedback}")
    for i, aq in enumerate(result.answered_questions, 1):
        print(f"{i}. [{aq.source}] {aq.question.text}\n   -> {aq.answer[:200]}")
    print(f"Total messages exchanged: {len(result.messages)}")
