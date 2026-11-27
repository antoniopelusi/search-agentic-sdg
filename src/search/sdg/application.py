from uuid import uuid4
import logging
from search.sdg.datamodel import MedicalPathway
from pydantic import BaseModel, PositiveInt
from typing import Annotated
from .agents import pathway_supervisor
from .agents import generate_pathway
from fastapi import FastAPI, Query


class PathwaysCreationParams(BaseModel):
    number: PositiveInt = 1


logger = logging.getLogger(__name__)


app = FastAPI()


@app.get(
    "/generate",
)
async def generate_pathways(query: Annotated[PathwaysCreationParams, Query()]) -> list[MedicalPathway]:
    # You can extract parameters from data if needed
    logger.info("Generating %s pathways", query)
    pathways = [await generate_one_pathway()]
    return pathways


@app.get("/pathway")
async def generate_single_pathway() -> MedicalPathway:
    logger.info("Creating single pathway")
    return await generate_pathway(str(uuid4()))


async def generate_one_pathway() -> MedicalPathway:
    response = await pathway_supervisor.ainvoke({"role": "user", "content": "Create a new medical pathway for a random user"})

    return MedicalPathway.model_validate_json(response["messages"][-1].content)
