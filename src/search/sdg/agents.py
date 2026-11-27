import logging
import os
from uuid import uuid4

from langchain.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from .llm import get_llm
from .datamodel import MedicalPathway, LabEvent, ProcedureEvent

from .prompts import (
    pathway_generator_prompt,
    pathway_supervisor_prompt,
    labevent_generator_prompt,
    procedure_generator_prompt,
)


logger = logging.getLogger(__name__)


model = get_llm(os.environ.get("SDG_LLM", "ollama-large"))


lab_generator = create_agent(
    model=model,
    system_prompt=labevent_generator_prompt,
    response_format=LabEvent,
    checkpointer=InMemorySaver(),
)


@tool(
    "create lab event",
    description="""
    Generate a lab event for blood analysis.
    
    This function creates a LabEvent containing blood analysis results for a specific subject
    and hospital admission. It invokes a lab event generator agent with the provided parameters
    and returns the generated lab event.
    
    Args:
        subject (str): The identifier or name of the subject for whom the lab event is being created.
        hospital_admission (str): The hospital admission identifier or reference associated with the lab event.
    
    Returns:
        LabEvent: A structured lab event object containing blood analysis data for the specified subject
                 and hospital admission.
    
    Example:
        >>> lab_event = generate_lab_event(subject="patient_123", hospital_admission="admission_456")
        >>> print(lab_event)
    """,
)
def generate_lab_event(subject: str, hospital_admission: str) -> LabEvent:
    response = lab_generator.invoke(
        {
            "role": "user",
            "content": f"Create a lab event for blood analysis for subject '{subject}' and hospital admission '{hospital_admission}'",
        }
    )

    logger.debug(response)

    return LabEvent.model_validate_json(response["messages"][-1].content)


procedure_generator = create_agent(
    model=model,
    system_prompt=procedure_generator_prompt,
    response_format=ProcedureEvent,
    checkpointer=InMemorySaver(),
)


@tool(
    "create procedure",
    description="""
    Generate a procedure event for a given subject and hospital admission.

    This function invokes the procedure generator to create a structured procedure
    event based on the provided subject and hospital admission information. It is
    designed to be used as a tool that agents can invoke to generate procedure data.

    Args:
        subject (str): The subject identifier or description for whom the procedure
            is being generated.
        hospital_admission (str): The hospital admission identifier or details
            associated with the procedure.

    Returns:
        ProcedureEvent: A validated ProcedureEvent object containing the generated
            procedure information.

    Raises:
        ValidationError: If the response cannot be validated as a ProcedureEvent.
    """,
)
def generate_procedure_events(subject: str, hospital_admission: str) -> ProcedureEvent:
    response = procedure_generator.invoke(
        {
            "role": "user",
            "content": f"Create a procedure for subject '{subject}' and hospital admission '{hospital_admission}'",
        }
    )

    logger.debug(response)

    return ProcedureEvent.model_validate_json(response["messages"][-1].content)


pathway_generator = create_agent(
    model=model,
    system_prompt=pathway_generator_prompt,
    tools=[generate_lab_event, generate_procedure_events],
    checkpointer=InMemorySaver(),
    response_format=MedicalPathway,
)


@tool(
    "create-pathway",
    description="""
    Generate a medical pathway for a given subject.

    This function invokes a pathway generator to create a structured medical pathway
    for a specific subject based on their identifier.

    Args:
        subject (str): The unique identifier of the subject for which to generate
            the medical pathway.

    Returns:
        MedicalPathway: A structured medical pathway object containing the generated
            pathway information for the specified subject.

    Example:
        >>> pathway = generate_pathway("SUBJECT_123")
        >>> print(pathway)
    """,
)
async def generate_pathway(subject: str) -> MedicalPathway:
    response = await pathway_generator.ainvoke(
        {
            "role": "user",
            "content": f"Generate a medical pathway for SUBJECT_ID {subject}",
        }
    )

    return MedicalPathway.model_validate_json(response["messages"][-1].content)


@tool("create subject", description="Create a new subject id")
def generate_subject_id() -> str:
    return "SUBJECT" + str(uuid4())


@tool("create hospital admission", description="Create a new hospital admission id")
def generate_hospital_admission_id() -> str:
    return "HADM" + str(uuid4())


# ENTRY POINT!
pathway_supervisor = create_agent(
    model=model,
    system_prompt=pathway_supervisor_prompt,
    tools=[generate_subject_id, generate_hospital_admission_id, generate_pathway],
    response_format=MedicalPathway,
)
