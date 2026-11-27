"""
SDG Creator Agent — LangGraph pipeline that turns the output of ``run_agent_interactive`` (explorer.py)
into a runnable Python package that generates synthetic data mimicking the original database.

Pipeline
--------
INPUT  : explorer result (SDGCreatorInput)  +  user generation prompt
         ↓
[schema_planner]      planning_model   -> JSON generation plan (retried; pipeline stops if no valid plan)
         ↓
[generator_designer]  code_model       -> models.py, agents.py
         ↓
[graph_assembler]     code_model       -> graph.py
         ↓
[code_writer]         code_model / planning_model -> run.py, README.md
         ↓
[critic]              critic_model     -> PASS/FAIL review (a Docker error always forces FAIL)
         ↓
[fix_code]            code_model       -> regenerates failing files; bounded by ``max_retries``
         ↓
[docker_validator]    (no LLM)         -> builds the image and imports the package in a locked-down container
         ↓
OUTPUT : package written to output_dir

Termination
-----------
``retry_count`` is incremented by every fix, and every cycle in the graph passes through ``fix_code``;
all loops are therefore bounded by ``max_retries``:

    critic --FAIL, retries left--> fix --> docker --error, retries left--> critic --(forced FAIL)--> fix ...

When Docker validation succeeds after a fix, the critic reviews the fixed files once more so the
final verdict always refers to the code that was actually validated (a PASS never re-triggers
Docker, and an exhausted FAIL ends the run).

Ablation switches (critic, docker, domain knowledge) live in :class:`~search.creator.config.CreatorConfig`.
"""

from __future__ import annotations

import json
import logging
import textwrap
from pathlib import Path
from typing import Any, Literal

import docker.errors
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_litellm import ChatLiteLLM
from langgraph.graph import END, MessagesState, StateGraph

from . import docker_utils
from .config import CreatorConfig
from .datamodel import CritiqueResult, SDGCreatorInput, SDGCreatorResult
from .instrumentation import RunRecorder
from .utils import extract_json, message_text, strip_code_fences

logger = logging.getLogger(__name__)

CODE_FILES = ("models.py", "agents.py", "graph.py", "run.py")
"""Files that the fix node may regenerate (the README never needs a code fix)."""


class SDGCreatorState(MessagesState):
    """
    State for the SDG Creator agent.

    Fields
    ------
    explorer_result : SDGCreatorInput
        Validated, slimmed-down projection of the explorer output.
    generation_prompt : str
        User instruction describing what to generate.
    generation_plan : dict | None
        Structured JSON plan produced by schema_planner.
    generated_files : dict[str, str] | None
        Map of filename → source code.
    critique : dict | None
        Structured critique ``{"verdict", "summary", "files", "fix_instructions"}``.
    docker_error : str | None
        stderr / build log from the last Docker validation (None on success or when skipped).
    docker_validated : bool
        True only if the Docker import check actually ran and passed.
    retry_count : int
        Number of fix cycles completed.
    output_dir : str
        Where the generated package is written.
    stages : dict
        Outcome log used by the experiment harness.
    """

    explorer_result: SDGCreatorInput
    generation_prompt: str
    generation_plan: dict | None
    generated_files: dict[str, str] | None
    critique: dict | None
    docker_error: str | None
    docker_validated: bool
    retry_count: int
    output_dir: str
    stages: dict


def _plan_is_valid(plan: Any) -> bool:
    """A usable plan is a dict with at least one entity that has a name."""
    if not isinstance(plan, dict):
        return False
    entities = plan.get("entities")
    return isinstance(entities, list) and bool(entities) and all(isinstance(e, dict) and e.get("name") for e in entities)


def create_sdg_creator(
    planning_model: Any,
    code_model: Any,
    critic_model: Any,
    max_retries: int | None = None,
    config: CreatorConfig | None = None,
    recorder: RunRecorder | None = None,
):
    """
    Create a LangGraph SDG Creator agent.

    Parameters
    ----------
    planning_model, code_model, critic_model:
        ``ChatLiteLLM``-compatible chat models for planning/README, code generation and review.
    max_retries:
        Convenience override for ``config.max_retries``.
    config:
        Behavioural switches (see :class:`CreatorConfig`).
    recorder:
        Optional run recorder; node names are attributed to its statistics.

    Returns
    -------
    Compiled LangGraph graph.
    """
    cfg = config or CreatorConfig()
    retries = cfg.max_retries if max_retries is None else max_retries

    def node(name: str, fn):
        """Wrap a node so the recorder attributes its time and LLM calls."""

        def wrapper(state: SDGCreatorState) -> dict[str, Any]:
            if recorder is None:
                return fn(state)
            with recorder.node(name):
                return fn(state)

        wrapper.__name__ = name
        return wrapper

    def _answered_questions_block(explorer_result: SDGCreatorInput) -> str:
        """Format answered_questions into a readable context block."""
        answered = explorer_result.answered_questions
        if not cfg.use_domain_knowledge or not answered:
            return "No additional domain knowledge available."
        return "\n\n".join(f"[{i}] Q ({aq.source}): {aq.question.text}\n    A: {aq.answer}" for i, aq in enumerate(answered, 1))

    def _stages(state: SDGCreatorState) -> dict[str, Any]:
        return json.loads(json.dumps(state.get("stages") or {}))  # deep copy

    def _text_of(response: Any) -> str:
        return message_text(response) if isinstance(response, AIMessage) else ""

    # ------------------------------------------------------------------ planner
    def schema_planner_node(state: SDGCreatorState) -> dict[str, Any]:
        """Analyse the explorer result and produce a structured generation plan (with retries)."""
        logger.info("SCHEMA PLANNER: analysing explorer output")
        er = state["explorer_result"]
        db_info = er.database_info
        actors = er.pathway_actors
        domain_knowledge = _answered_questions_block(er)

        system = SystemMessage(
            content=textwrap.dedent("""
            You are a data-modelling expert specialising in synthetic data generation.

            Your task is to analyse the outputs of a database exploration agent and
            produce a STRUCTURED GENERATION PLAN in JSON that will guide code generation.

            The plan must be a JSON object with the following schema:
            {
              "description": "one-sentence summary of what will be generated",
              "entities": [
                {
                  "name": "EntityName",           // PascalCase, maps to a Pydantic model
                  "db_table": "TABLE_NAME",        // source table in the original DB
                  "role": "root|child|leaf",       // root = no FK deps, child = depends on root, leaf = depends on child
                  "depends_on": ["EntityName"],    // entities that must be created first
                  "fields": [
                    {
                      "name": "field_name",
                      "type": "str|int|float|bool|datetime|Enum",
                      "description": "what this field represents",
                      "distribution_hint": "free text: typical values, ranges, patterns",
                      "enum_values": ["VAL1", "VAL2"]   // only if type == Enum
                    }
                  ],
                  "generation_notes": "domain knowledge relevant to realistic generation"
                }
              ],
              "generation_order": ["EntityName", ...],  // topological order (roots first)
              "agent_roles": {
                "EntityName": "what the per-entity agent should do in one sentence"
              }
            }

            Use ONLY information explicitly present in the inputs.
            Do NOT invent tables or columns not mentioned.
            Focus on the entities that are relevant to the user's generation prompt.
            Respond with the JSON object only.
        """)
        )
        user = HumanMessage(
            content=textwrap.dedent(f"""
            ## User generation prompt
            {state["generation_prompt"]}

            ## Rephrased dataset description
            {er.rephrased_description or "Not available"}

            ## Database analysis summary
            {db_info.summary if db_info else "Not available"}

            ## Semantic analysis
            {(db_info.semantic_analysis if db_info else None) or "Not available"}

            ## Pathway actors analysis
            {actors.analysis if actors else "Not available"}

            ## Validation feedback
            {actors.validation.feedback if actors and actors.validation else "Not available"}

            ## Domain knowledge (from answered questions)
            {domain_knowledge}

            Produce the JSON generation plan now.
        """)
        )

        plan = None
        produced: list[Any] = [system, user]
        attempts = 0
        for attempts in range(1, cfg.max_plan_attempts + 1):
            response = planning_model.invoke([system, user])
            produced.append(response)
            try:
                candidate = extract_json(_text_of(response))
            except ValueError as exc:
                logger.error("Plan attempt %d: no JSON (%s)", attempts, exc)
                continue
            if _plan_is_valid(candidate):
                plan = candidate
                logger.info("Plan parsed: %d entities, order: %s", len(plan["entities"]), plan.get("generation_order", []))
                break
            logger.error("Plan attempt %d: JSON is not a valid plan", attempts)

        stages = _stages(state)
        stages["plan"] = {"parsed": plan is not None, "attempts": attempts, "entities": len(plan["entities"]) if plan else 0}
        return {"messages": produced, "generation_plan": plan, "stages": stages}

    # ------------------------------------------------------------ models/agents
    def generator_designer_node(state: SDGCreatorState) -> dict[str, Any]:
        """Generate models.py and agents.py from the generation plan."""
        logger.info("GENERATOR DESIGNER: writing models.py and agents.py")
        plan = state["generation_plan"]
        assert plan is not None  # guarded by routing
        domain_knowledge = _answered_questions_block(state["explorer_result"])
        plan_json = json.dumps(plan, indent=2)

        models_system = SystemMessage(
            content=textwrap.dedent(f"""
            You are an expert Python developer generating production-quality Pydantic v2 models
            for a synthetic data generation package.

            Rules:
            1. Use `from pydantic import BaseModel, Field` and standard library types only.
            2. Every model class must have a rich docstring that:
               - Describes what the entity represents in the domain
               - Documents every field with its meaning, typical values and constraints
               - Embeds relevant domain knowledge from the Q&A section below
            3. Use `Annotated` + `Field(description=...)` for every field.
            3b. Numeric fields must NOT use `ge=`, `le=`, `gt=`, `lt=` or `multiple_of=` in
               `Field(...)`.  The structured-output API used at runtime rejects JSON-schema
               `minimum`/`maximum` on numbers, so any such constraint makes every generation
               request fail with a provider-side BadRequestError even though the code is valid
               Python.  Express value ranges and distributions in the Field `description=`, in
               the docstring and in the agent system prompts instead.
            3c. Keep every model SIMPLE: at most ~15 fields, flat (no nested models, no
               deeply nested lists of models), and prefer plain scalar types and simple
               StrEnums.  The structured-output API compiles the schema and rejects models it
               deems too complex ("compilation exceeded limits: Schema is too complex"), so a
               wide or deeply nested entity model makes every request for that entity fail at
               runtime.  If an entity has more fields, model the most important ones and note
               the remainder in the docstring.
            4. For Enum fields, define a `StrEnum` class above the model.
            5. Add `# domain knowledge:` inline comments where a distribution_hint is given.
            6. The file must be completely self-contained (no imports from this package).
            7. Output ONLY the Python source code, no markdown fences.

            ## Domain knowledge to embed in docstrings and comments
            {domain_knowledge}
        """)
        )
        models_user = HumanMessage(
            content=textwrap.dedent(f"""
            Generate `models.py` for this generation plan:

            {plan_json}

            Remember: rich docstrings, Field descriptions, inline distribution hints.
            Output ONLY valid Python source code.
        """)
        )
        models_response = code_model.invoke([models_system, models_user])
        models_src = strip_code_fences(_text_of(models_response))

        agents_system = SystemMessage(
            content=textwrap.dedent(f"""
            You are an expert Python developer generating a LangGraph-based synthetic data
            generation package.

            Your task is to write `agents.py`.  It must contain:
            1. One agent per entity, created with `from langchain.agents import create_agent`
               (valid in langchain 1.x; signature:
               `create_agent(model, tools=[...], system_prompt=..., response_format=<PydanticModel>)`).
               The only third-party packages available at runtime are: langgraph, langchain,
               langchain-core, langchain-litellm, pydantic, litellm, fastapi, uvicorn.  Do NOT
               import langchain_openai, langchain_community or any other package.
            2. One LangChain tool per entity.  Import `tool` from `langchain_core.tools` and
               decorate each generator, e.g.::

                   @tool
                   async def generate_patient(context: str = "") -> Patient:
                       ...  # invoke the agent / structured-output chain, return a Patient instance

               Each tool invokes its agent and returns a validated Pydantic model instance.
               `build_tools(model)` must return a dict mapping each entity name to its TOOL OBJECT
               (a `@tool`-decorated function), NEVER to a plain function: the graph calls
               `tool.ainvoke({{"context": ...}})`, which plain functions do not support.
            3. The chat model is INJECTED, never created here.  Do NOT instantiate `ChatLiteLLM`
               (or any LLM) at module level and NEVER hard-code a model name such as "gpt-4o-mini".
               Instead expose `def build_tools(model) -> dict[str, <tool>]` that receives the
               ChatLiteLLM-compatible `model`, creates the agents from it with `create_agent(model, ...)`
               inside that function, and returns a dict mapping each entity name to its tool.
            4. System prompts for each agent must:
               - Be highly specific to the entity's domain role
               - Encode realistic value distributions from the plan
               - State that duplicate and near-duplicate records occur naturally in real data and are acceptable in moderation, but that each record must be drawn independently from the entity's full value distribution: vary every field across its realistic range instead of defaulting to the modal or most typical value, and cover the spread of the distribution (including plausible tails), not only its centre
               - Embed domain knowledge from the Q&A below as explicit instructions
               - Reference the Pydantic model fields and their constraints
            5. Import the Pydantic models from `.models` (relative import).
            6. The file must expose a module-level `__all__` containing `build_tools`.
            7. Output ONLY the Python source code, no markdown fences.

            ## Domain knowledge to embed in agent system prompts
            {domain_knowledge}

            ## Agent roles from the plan
            {json.dumps(plan.get("agent_roles", {}), indent=2)}
        """)
        )
        agents_user = HumanMessage(
            content=textwrap.dedent(f"""
            Generate `agents.py` for this generation plan.
            The Pydantic models are defined in `models.py` (already generated).

            Generation plan:
            {plan_json}

            ## models.py content (for reference)
            {models_src}

            Output ONLY valid Python source code.
        """)
        )
        agents_response = code_model.invoke([agents_system, agents_user])
        agents_src = strip_code_fences(_text_of(agents_response))

        files = dict(state.get("generated_files") or {})
        files["models.py"] = models_src
        files["agents.py"] = agents_src
        return {
            "messages": [models_system, models_user, models_response, agents_system, agents_user, agents_response],
            "generated_files": files,
        }

    # -------------------------------------------------------------------- graph
    def graph_assembler_node(state: SDGCreatorState) -> dict[str, Any]:
        """Generate graph.py: the top-level LangGraph workflow."""
        logger.info("GRAPH ASSEMBLER: writing graph.py")
        plan = state["generation_plan"]
        files = dict(state.get("generated_files") or {})
        agents_src = files.get("agents.py", "")

        system = SystemMessage(
            content=textwrap.dedent("""
            You are an expert in LangGraph who generates production-quality graph wiring code.

            Your task is to write `graph.py`.  It must:
            1. Import `build_tools` from `.agents` (relative import).  Inside
               `create_generation_graph(model, n_records)` call `build_tools(model)` so the injected
               model is the one the agents use.
            2. Define a `GenerationState(TypedDict)` that accumulates generated records.
            3. Create one LangGraph node per entity that calls the corresponding tool.  The values
               of the `build_tools` dict are LangChain tool objects: invoke them with
               `await tool.ainvoke({"context": ...})` — NEVER with a direct `await tool(...)`,
               which raises AttributeError at request time.
               CRITICAL: every per-record tool invocation must receive a UNIQUE context string.
               The serving endpoint caches identical requests, so calling the tool with the same
               context for each record returns the same record every time (near-100% duplicates).
               Inside the generation loop, append a varying suffix to the base context, e.g.
               `context = f"{base_context} (record {i + 1} of {n_records})"`.
               The context must ALSO carry a per-record TARGET HINT for the entity's key field
               (the target/score column or the field whose distribution the plan describes most
               richly): derive a stratification cycle from the plan's distribution hints (e.g.
               a list of values spread over the realistic range, modal values more frequent)
               and include the i-th value in the context, e.g.
               `context = f"{base_context} (record {i + 1} of {n}; generate a sample whose
               {field} is approximately {value})"`.  Without the hint, agents collapse every
               record onto the modal value even when requests are unique.
               FINALLY, the node must COLLECT DISTINCT RECORDS by rejection: serialise each
               generated record, and if it exactly equals an already-accepted record, discard
               it and re-invoke the tool with a fresh unique context (increment an attempt
               counter; cap total attempts at $4\times$ the requested record count and return
               however many distinct records were obtained).
            4. Wire nodes in the topological order specified in the generation plan
               (roots first, children after their dependencies).
            5. Expose a `create_generation_graph(model, n_records=10)` factory function
               that accepts a ChatLiteLLM-compatible model and returns a compiled graph.
            6. The compiled graph, when invoked, must produce a dict with key `records`
               containing a list of serialised generated objects (Pydantic `.model_dump()`).
               Every node is an `async def` and the graph is run with `await graph.ainvoke(...)`
               (the tools are async).  `GenerationState` must declare `n_records`, `instructions`
               and `records`, so the request's `instructions` reaches the nodes.
            7. Add clear comments explaining each edge and the dependency rationale.
            8. Output ONLY valid Python source code, no markdown fences.
        """)
        )
        user = HumanMessage(
            content=textwrap.dedent(f"""
            Generation plan (use generation_order for node wiring):
            {json.dumps(plan, indent=2)}

            ## agents.py (for import reference — use only the tool function names)
            {agents_src}

            Write `graph.py` now.  Output ONLY valid Python source code.
        """)
        )
        response = code_model.invoke([system, user])
        files["graph.py"] = strip_code_fences(_text_of(response))
        return {"messages": [system, user, response], "generated_files": files}

    # --------------------------------------------------------------- run/README
    def code_writer_node(state: SDGCreatorState) -> dict[str, Any]:
        """Generate run.py (entry point) and README.md (documentation)."""
        logger.info("CODE WRITER: writing run.py and README.md")
        plan = state["generation_plan"]
        files = dict(state.get("generated_files") or {})
        er = state["explorer_result"]
        domain_knowledge = _answered_questions_block(er)

        run_system = SystemMessage(
            content=textwrap.dedent("""
            You are an expert Python developer specialising in FastAPI.

            Write `run.py`: a FastAPI REST API server for the synthetic data generation package.

            Requirements:
            1. Import FastAPI, uvicorn, and Pydantic from the standard packages.
            2. Read model configuration from environment variables:
                   SDG_MODEL    — LiteLLM model string (required)
                   SDG_API_BASE — LiteLLM api_base URL (required)
                Read them lazily inside a `_get_llm()` helper (cached), NOT at import time, and
                raise a clear RuntimeError there if either is missing.  Importing `run.py` must
                succeed when the variables are unset.
            3. Build the model with `from langchain_litellm import ChatLiteLLM` (never
               langchain_community or langchain_openai, which are not installed):
               `ChatLiteLLM(model=..., api_base=..., temperature=1.0)`.  The explicit
               temperature is REQUIRED: without it the serving endpoint applies a low default
               and the generated records collapse onto modal values (near-duplicate output).
            4. Define two Pydantic request/response models:
               - `GenerateRequest`: fields `n_records: int = 10` and
                 `instructions: str = ""` (free-text hint to guide generation)
               - `GenerateResponse`: field `records: list[dict]`
            5. Expose exactly two endpoints:
               - `GET /health` → returns `{"status": "ok"}`
               - `POST /generate` → accepts `GenerateRequest` body
                   a. Call `create_generation_graph` (imported at the top of the module with
                      a relative import `from .graph import create_generation_graph`), passing the model
                      and `n_records` from the request.
                   b. Pass `instructions` as an additional input key in the graph
                      invocation so nodes can optionally use it to guide generation.
                      The graph's nodes are async: declare the endpoint `async def generate(...)` and
                      run the graph with `result = await graph.ainvoke({...})`.  NEVER call the
                      synchronous `graph.invoke` (it raises TypeError on async nodes).
                   c. Return `GenerateResponse(records=result["records"])`.
            6. Add a `if __name__ == "__main__":` block that starts uvicorn on
               host `os.environ.get("SDG_HOST", "127.0.0.1")` (loopback by default, never hard-code
               `0.0.0.0`), port `int(os.environ.get("PORT", 8080))`.
               The package is launched as `python -m sdg_package.run`, so you MUST pass the app
               OBJECT: `uvicorn.run(app, host=host, port=port)`.  NEVER pass an import string such
               as `"run:app"` — it cannot be imported in that layout and the server fails to start.
            7. The module must be importable without side-effects (no uvicorn
               start, no LLM calls) — only the `if __name__ == "__main__"` block
               starts the server.
            8. Output ONLY valid Python source code, no markdown fences.
        """)
        )
        plan_summary = {"description": (plan or {}).get("description"), "generation_order": (plan or {}).get("generation_order")}
        run_user = HumanMessage(
            content=textwrap.dedent(f"""
            Generation plan summary:
            {json.dumps(plan_summary, indent=2)}

            Write `run.py` now.  Output ONLY valid Python source code.
        """)
        )
        run_response = code_model.invoke([run_system, run_user])
        files["run.py"] = strip_code_fences(_text_of(run_response))

        readme_system = SystemMessage(
            content=textwrap.dedent("""
            You are a technical writer creating documentation for a synthetic data generation package.

            Write a README.md that covers:
            1. What this package generates and why
            2. Package structure (models.py, agents.py, graph.py, run.py)
            3. How to run the FastAPI server:
               - Required environment variables: SDG_MODEL, SDG_API_BASE; optional PORT (default 8080), SDG_HOST (default 127.0.0.1)
               - Start: `python -m <package>.run`
               - Endpoints:
                   GET  /health    → liveness check
                   POST /generate  → body: {"n_records": 10, "instructions": "..."}
                                     response: {"records": [...]}
            4. Entity descriptions — one section per entity with field-level documentation
            5. Domain knowledge notes — embed ALL answered questions and their answers as
               a "Domain Knowledge" section so future developers understand the data model
            6. Dependencies and environment variables required
            Output ONLY valid Markdown.
        """)
        )
        readme_user = HumanMessage(
            content=textwrap.dedent(f"""
            Generation plan:
            {json.dumps(plan, indent=2)}

            ## Domain knowledge (answered questions — embed ALL of these)
            {domain_knowledge}

            ## Original dataset description
            {er.rephrased_description or "Not available"}

            Write README.md now.
        """)
        )
        readme_response = planning_model.invoke([readme_system, readme_user])
        files["README.md"] = strip_code_fences(_text_of(readme_response))

        stages = _stages(state)
        stages["files_emitted"] = sorted(name for name, src in files.items() if src.strip())
        return {
            "messages": [run_system, run_user, run_response, readme_system, readme_user, readme_response],
            "generated_files": files,
            "stages": stages,
        }

    # ------------------------------------------------------------------- critic
    def critic_node(state: SDGCreatorState) -> dict[str, Any]:
        """Review all generated files. A Docker error forces the verdict to FAIL (so progress is guaranteed)."""
        logger.info("CRITIC: reviewing generated code (retry %d)", state.get("retry_count", 0))
        files = state.get("generated_files") or {}
        docker_error = state.get("docker_error")

        error_context = f"\n\n## Docker validation error (fix this!)\n```\n{docker_error}\n```" if docker_error else ""
        files_block = "\n\n".join(f"### {fname}\n```\n{src}\n```" for fname, src in files.items())

        system = SystemMessage(
            content=textwrap.dedent("""
            You are a senior Python code reviewer specialising in LangGraph and Pydantic v2.

            Facts about the runtime (do not flag these as defects): langchain 1.x provides
            `from langchain.agents import create_agent`; `ChatLiteLLM` comes from `langchain_litellm`;
            the only installed third-party packages are langgraph, langchain, langchain-core,
            langchain-litellm, pydantic, litellm, fastapi and uvicorn.  Importing any other package
            (e.g. langchain_openai, langchain_community) IS a defect.

            Further defects to flag: a hard-coded model name or module-level `ChatLiteLLM(...)` in
            agents.py (the model must be injected from run.py via the graph factory), sync
            `graph.invoke` on a graph with async nodes (use `await graph.ainvoke`), any
            `ge=`, `le=`, `gt=`, `lt=` or `multiple_of=` constraint on a numeric field in
            models.py, and a graph.py generation loop that invokes a per-record tool with a
            context that does not vary between records.  Constraints of that kind are valid
            Pydantic but the structured-output API rejects JSON-schema minimum/maximum on
            numbers, so the package imports and serves /health fine yet every /generate request
            fails with a provider-side BadRequestError; a constant per-record context is valid
            Python but identical requests are cached upstream, so every generated record comes
            back identical (near-100% duplicates).  Ranges belong in Field descriptions and
            agent system prompts; per-record contexts must carry a varying suffix such as the
            record index, plus a per-record target hint for the entity's key field, and run.py
            must pass `temperature=1.0` to `ChatLiteLLM` --- without these, records collapse
            onto modal values even when requests are unique.

            CRITICAL cross-file contract: the values of the dict returned by `build_tools` in
            agents.py must be LangChain `@tool`-decorated objects, and the nodes in graph.py must
            call them with `await tool.ainvoke({...})`.  A `build_tools` dict whose values are plain
            functions, or a graph node that calls a tool directly (`await fn(...)`) instead of via
            `.ainvoke`, IS a defect: the package imports and starts fine but every /generate
            request then crashes with AttributeError.

            Review the generated synthetic data generation package for:
            1. Correct Pydantic v2 syntax (BaseModel, Field, Annotated, validators)
            2. Correct LangGraph patterns (StateGraph, nodes, edges, compile)
            3. Consistent imports across files (relative imports from . are correct)
            4. Logical consistency between models.py, agents.py, graph.py and run.py
            5. The graph respects the dependency order from the generation plan
            6. agent system prompts are specific and domain-aware
            7. run.py is importable without side-effects (no uvicorn start on import,
               no LLM calls at import time).  Reading SDG_MODEL / SDG_API_BASE lazily inside a
               helper is correct and preferred.  The server must be started with
               `uvicorn.run(app, ...)` (app object); an import string like "run:app" is a defect
               because the package runs as `python -m sdg_package.run`.
            8. POST /generate correctly passes `instructions` from the request body into
               the graph invocation alongside `n_records`

            Respond with ONLY a JSON object:
            {
              "verdict": "PASS" or "FAIL",
              "summary": "one-sentence overall assessment",
              "files": {
                "models.py":  "specific feedback or 'OK'",
                "agents.py":  "specific feedback or 'OK'",
                "graph.py":   "specific feedback or 'OK'",
                "run.py":     "specific feedback or 'OK'",
                "README.md":  "specific feedback or 'OK'"
              },
              "fix_instructions": "precise instructions for the code_model to fix issues (empty string if PASS)"
            }
        """)
        )
        user = HumanMessage(
            content=textwrap.dedent(f"""
            ## Generation plan
            {json.dumps(state.get("generation_plan"), indent=2)}

            ## Generated files
            {files_block}
            {error_context}

            Review and respond with JSON only.
        """)
        )
        response = critic_model.invoke([system, user])

        try:
            critique = extract_json(_text_of(response))
            if not isinstance(critique, dict):
                raise TypeError("critique is not an object")
        except (ValueError, TypeError) as exc:
            logger.error("Failed to parse critique JSON: %s", exc)
            critique = {"verdict": "FAIL", "summary": "Could not parse critic response", "files": {}, "fix_instructions": _text_of(response)[:2000]}

        if critique.get("verdict") not in ("PASS", "FAIL"):
            critique["verdict"] = "FAIL"
        if not isinstance(critique.get("files"), dict):
            critique["files"] = {}
        if docker_error:
            critique["verdict"] = "FAIL"
            critique["fix_instructions"] = f"{critique.get('fix_instructions', '')}\n\nThe Docker import check failed with:\n{docker_error[-3000:]}".strip()
        logger.info("Critique verdict: %s — %s", critique["verdict"], critique.get("summary"))

        stages = _stages(state)
        stages.setdefault("critic_verdicts", []).append(critique["verdict"])
        return {"messages": [system, user, response], "critique": critique, "stages": stages}

    # ---------------------------------------------------------------------- fix
    def fix_code_node(state: SDGCreatorState) -> dict[str, Any]:
        """Regenerate failing files from critic feedback and/or the Docker error."""
        logger.info("FIX CODE: applying feedback (retry %d)", state.get("retry_count", 0))
        critique = state.get("critique") or {}
        docker_error = state.get("docker_error")
        fix_instructions = critique.get("fix_instructions", "")
        if docker_error and docker_error not in fix_instructions:
            fix_instructions = f"{fix_instructions}\n\nThe Docker import check failed with:\n{docker_error[-3000:]}".strip()
        files = dict(state.get("generated_files") or {})

        failing_files = {fname: fb for fname, fb in (critique.get("files") or {}).items() if fname in CODE_FILES and fb and str(fb).strip().upper() != "OK" and fname in files}
        if not failing_files:
            # The critic named no file (or there was no critic): fall back to all code files.
            failing_files = {fname: "see fix instructions" for fname in CODE_FILES if fname in files}

        system = SystemMessage(
            content=textwrap.dedent(f"""
            You are an expert Python developer fixing issues in a LangGraph synthetic data
            generation package.

            Fix ONLY the files listed below.  Do not change files that are already correct.

            ## Fix instructions
            {fix_instructions}

            ## Per-file feedback
            {json.dumps(failing_files, indent=2)}

            For each file that needs fixing, output:
            === FILE: <filename> ===
            <complete corrected source code>
            === END FILE ===

            Output ONLY these blocks, nothing else.
        """)
        )
        files_block = "\n\n".join(f"### {fname}\n```\n{src}\n```" for fname, src in files.items() if fname in failing_files)
        user = HumanMessage(
            content=textwrap.dedent(f"""
            ## Files that need fixing
            {files_block}

            ## Generation plan (for reference)
            {json.dumps(state.get("generation_plan"), indent=2)}

            Apply fixes now.
        """)
        )
        response = code_model.invoke([system, user])

        fixed: list[str] = []
        content = _text_of(response)
        for part in content.split("=== FILE:")[1:]:
            if "===" not in part:
                continue
            header, rest = part.split("===", 1)
            fname = header.strip()
            body = strip_code_fences(rest.split("=== END FILE ===")[0].strip())
            if fname in files and fname in CODE_FILES and body:
                files[fname] = body
                fixed.append(fname)
                logger.info("Fixed %s (%d chars)", fname, len(body))

        stages = _stages(state)
        stages.setdefault("fixes", []).append(fixed)
        return {
            "messages": [system, user, response],
            "generated_files": files,
            "retry_count": state.get("retry_count", 0) + 1,
            "docker_error": None,
            "stages": stages,
        }

    # ------------------------------------------------------------------- docker
    def docker_validator_node(state: SDGCreatorState) -> dict[str, Any]:
        """Write the package to output_dir and import it in a locked-down container (no LLM)."""
        logger.info("DOCKER VALIDATOR: building and importing the package")
        files = state.get("generated_files") or {}
        output_dir = Path(state["output_dir"])
        docker_utils.write_package(output_dir, files, cfg.docker_base_image)

        stages = _stages(state)
        history = stages.setdefault("docker", [])
        docker_error: str | None = None
        validated = False
        try:
            client = docker_utils.get_client(cfg.docker_timeout)
            client.ping()
        except docker.errors.DockerException as exc:
            logger.warning("Docker unavailable (%s); import check skipped", exc)
            history.append({"status": "unavailable"})
            return {"docker_error": None, "docker_validated": False, "stages": stages}

        tag = docker_utils.new_image_tag()
        try:
            build_error = docker_utils.build_image(client, output_dir, tag)
            if build_error:
                docker_error = f"Docker build failed:\n{build_error[-3000:]}"
                history.append({"status": "build_error"})
            else:
                import_error = docker_utils.run_import_check(client, tag)
                if import_error:
                    docker_error = import_error[-3000:]
                    history.append({"status": "import_error"})
                else:
                    validated = True
                    history.append({"status": "ok"})
        except docker.errors.DockerException as exc:
            docker_error = f"Docker error: {exc}"
            history.append({"status": "docker_error"})
        finally:
            docker_utils.remove_image(client, tag)

        if docker_error:
            logger.warning("Docker validation failed:\n%s", docker_error[:500])
        return {"docker_error": docker_error, "docker_validated": validated, "stages": stages}

    # ------------------------------------------------------------------ routing
    def after_planner(state: SDGCreatorState) -> Literal["design", "end"]:
        return "design" if state.get("generation_plan") else "end"

    def _next_validation() -> Literal["docker", "end"]:
        return "docker" if cfg.enable_docker else "end"

    def after_code_writer(state: SDGCreatorState) -> Literal["critic", "docker", "end"]:
        return "critic" if cfg.enable_critic else _next_validation()

    def after_critic(state: SDGCreatorState) -> Literal["fix", "docker", "end"]:
        critique = state.get("critique") or {}
        if critique.get("verdict") == "FAIL":
            if state.get("retry_count", 0) < retries:
                logger.info("→ FAIL (retry %d/%d): routing to FIX CODE", state.get("retry_count", 0) + 1, retries)
                return "fix"
            # Retries exhausted: validate once more only if the current code has not passed Docker yet.
            return "end" if state.get("docker_validated") else _next_validation()
        # PASS: validate in Docker unless this exact code has already passed it.
        return "end" if state.get("docker_validated") else _next_validation()

    def after_fix(state: SDGCreatorState) -> Literal["critic", "docker", "end"]:
        # A fix is always re-validated; with Docker disabled the critic is the only validator left.
        if cfg.enable_docker:
            return "docker"
        return "critic" if cfg.enable_critic else "end"

    def after_docker(state: SDGCreatorState) -> Literal["critic", "fix", "end"]:
        if state.get("docker_error"):
            if state.get("retry_count", 0) < retries:
                return "critic" if cfg.enable_critic else "fix"
            return "end"
        # Success: if the critic has not yet approved the current code (it judged the pre-fix
        # version FAIL), let it review the fixed files so the final verdict matches the final code.
        if cfg.enable_critic and (state.get("critique") or {}).get("verdict") == "FAIL":
            return "critic"
        return "end"

    # -------------------------------------------------------------------- build
    workflow = StateGraph(SDGCreatorState)
    workflow.add_node("schema_planner", node("schema_planner", schema_planner_node))
    workflow.add_node("generator_designer", node("generator_designer", generator_designer_node))
    workflow.add_node("graph_assembler", node("graph_assembler", graph_assembler_node))
    workflow.add_node("code_writer", node("code_writer", code_writer_node))
    workflow.add_node("critic", node("critic", critic_node))
    workflow.add_node("fix_code", node("fix_code", fix_code_node))
    workflow.add_node("docker_validator", node("docker_validator", docker_validator_node))

    workflow.set_entry_point("schema_planner")
    workflow.add_conditional_edges("schema_planner", after_planner, {"design": "generator_designer", "end": END})
    workflow.add_edge("generator_designer", "graph_assembler")
    workflow.add_edge("graph_assembler", "code_writer")
    workflow.add_conditional_edges("code_writer", after_code_writer, {"critic": "critic", "docker": "docker_validator", "end": END})
    workflow.add_conditional_edges("critic", after_critic, {"fix": "fix_code", "docker": "docker_validator", "end": END})
    workflow.add_conditional_edges("fix_code", after_fix, {"critic": "critic", "docker": "docker_validator", "end": END})
    workflow.add_conditional_edges("docker_validator", after_docker, {"critic": "critic", "fix": "fix_code", "end": END})

    return workflow.compile()


# ---------------------------------------------------------------------------
# Public runner
# ---------------------------------------------------------------------------


def run_sdg_creator(
    explorer_result: SDGCreatorInput,
    generation_prompt: str,
    output_dir: str | Path,
    planning_model: Any,
    code_model: Any,
    critic_model: Any,
    max_retries: int | None = None,
    config: CreatorConfig | None = None,
    recorder: RunRecorder | None = None,
) -> SDGCreatorResult:
    """
    Run the SDG Creator agent end-to-end.

    Parameters
    ----------
    explorer_result:
        Validated :class:`SDGCreatorInput` (``ExplorerResult.to_sdg_input()``).
    generation_prompt:
        Natural-language description of what to generate.
    output_dir:
        Directory where the generated package files are written (by the Docker validator;
        with Docker disabled the files are still written at the end of the run).
    planning_model, code_model, critic_model:
        ``ChatLiteLLM``-compatible chat models.
    max_retries:
        Convenience override for ``config.max_retries``.
    config:
        Behavioural switches (ablations).
    recorder:
        Optional run recorder (tokens, tool calls, timings).
    """
    cfg = config or CreatorConfig()
    agent = create_sdg_creator(planning_model, code_model, critic_model, max_retries=max_retries, config=cfg, recorder=recorder)

    initial_state: dict[str, Any] = {
        "messages": [],
        "explorer_result": explorer_result,
        "generation_prompt": generation_prompt,
        "generation_plan": None,
        "generated_files": {},
        "critique": None,
        "docker_error": None,
        "docker_validated": False,
        "retry_count": 0,
        "output_dir": str(output_dir),
        "stages": {},
    }
    # 100 was too small: a full generate->critique->fix->re-critique cycle costs many node
    # visits, and with a strict (different-model) critic the loop can exhaust the limit
    # before the retry budget terminates it — surfacing as GraphRecursionError instead of
    # a bounded FAIL.  400 lets max_retries bound the loop; the retries counter, not the
    # graph limit, is the termination guarantee.
    run_config: dict[str, Any] = {"recursion_limit": 400}
    if recorder is not None:
        run_config["callbacks"] = [recorder]

    logger.info("SDG CREATOR: starting (output_dir=%s)", output_dir)
    result = agent.invoke(initial_state, run_config)  # type: ignore[arg-type]

    files: dict[str, str] = result.get("generated_files") or {}
    if files and not cfg.enable_docker:
        docker_utils.write_package(Path(output_dir), files, cfg.docker_base_image)

    raw_critique = result.get("critique")
    sdg_result = SDGCreatorResult(
        generated_files=files,
        generation_plan=result.get("generation_plan"),
        critique=CritiqueResult.from_dict(raw_critique) if raw_critique else None,
        docker_error=result.get("docker_error"),
        retry_count=result.get("retry_count", 0),
        output_dir=str(output_dir),
        docker_validated=bool(result.get("docker_validated", False)),
        stages=result.get("stages") or {},
    )
    logger.info(
        "SDG CREATOR: done (verdict=%s, docker_validated=%s, files=%s)",
        sdg_result.critique.verdict if sdg_result.critique else "N/A",
        sdg_result.docker_validated,
        list(sdg_result.generated_files),
    )
    return sdg_result


# Example usage (hardcoded for testing)
if __name__ == "__main__":
    import os

    from search.creator.explorer import run_agent_interactive

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", datefmt="%H:%M:%S", force=True)

    DB_PATH = "mimic3.db"
    USER_DESCRIPTION = """
    This is a medical database containing information about hospital patients.
    It includes tables for patient admissions, ICU stays, diagnoses, procedures,
    lab events, prescriptions, and various other clinical events.
    """
    GENERATION_PROMPT = "Generate realistic patient pathways including hospital admissions, laboratory events and clinical procedures that faithfully mimic the statistical distributions and clinical patterns found in the MIMIC-III database."
    OUTPUT_DIR = "generated_sdg"
    MODEL = os.environ["SDG_MODEL"]
    API_BASE = os.environ["SDG_API_BASE"]

    explorer_result = run_agent_interactive(DB_PATH, USER_DESCRIPTION, MODEL, API_BASE)
    llm = ChatLiteLLM(model=MODEL, api_base=API_BASE)
    sdg_result = run_sdg_creator(explorer_result.to_sdg_input(), GENERATION_PROMPT, OUTPUT_DIR, llm, llm, llm)

    print(f"verdict={sdg_result.critique.verdict if sdg_result.critique else 'N/A'} docker_validated={sdg_result.docker_validated}")
    for fname, src in sdg_result.generated_files.items():
        print(f"  {fname}: {src.count(chr(10))} lines")
