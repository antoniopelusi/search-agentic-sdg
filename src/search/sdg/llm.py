import logging
import os

from dotenv import load_dotenv
from langchain_litellm import ChatLiteLLM

load_dotenv()


logger = logging.getLogger(__name__)


def get_llm(name: str, temperature: float = 0.5) -> ChatLiteLLM:
    logger.info("Generating model for %s using temperature %f", name, temperature)
    match name:
        case "ollama-small":
            return ChatLiteLLM(
                model="ollama/qwen3.5:0.8b",  # small, local, model
                temperature=temperature,
            )
        case "ollama-medium":
            return ChatLiteLLM(
                model="ollama/qwen3.5:9b",  # less small, local, model
                temperature=temperature,
            )
        case "ollama-large":
            return ChatLiteLLM(
                model="ollama/gpt-oss:20b",  # decent size, local, model
                temperature=temperature,
            )
        case "openai-compatible":
            return ChatLiteLLM(
                model=os.environ.get("SDG_MODEL", "openai/gpt-4o"),
                api_base=os.environ.get("SDG_API_BASE", ""),
                temperature=temperature,
            )

        case _:
            logger.error("Unknow model name")
            raise ValueError("Unknown name")
