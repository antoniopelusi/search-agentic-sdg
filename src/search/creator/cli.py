"""CLI application for running the search creator agent."""

import argparse
import os
import sys

from search.creator.datamodel import ExplorerResult
from search.creator.explorer import run_agent_interactive


def create_cli() -> argparse.ArgumentParser:
    """Create and configure the CLI argument parser."""
    parser = argparse.ArgumentParser(description="Run the search creator agent")
    parser.add_argument("--database", "-d", required=True, help="Path to the SQLite database")
    parser.add_argument("--description", "-t", required=True, help="Dataset description to analyze")
    parser.add_argument(
        "--model",
        default=os.environ.get("SDG_MODEL", "openai/gpt-4o"),
        help="LLM model to use for the agent run",
    )
    parser.add_argument(
        "--api-base",
        default=os.environ.get("SDG_API_BASE", ""),
        help="Base URL for the LLM API (no default; it decides where the data is sent)",
    )
    parser.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="Environment variable containing the API key to export as OPENAI_API_KEY",
    )
    return parser


def print_result(result: ExplorerResult) -> None:
    """Print a readable summary of the agent run result."""
    print(f"Rephrased description:\n{result.rephrased_description}")
    print("\n" + "=" * 80 + "\n")

    if result.database_info:
        print("Database Analysis Summary:")
        print(result.database_info.summary)
        print("\n" + "=" * 80 + "\n")

    if result.pathway_actors:
        print("Pathway Actors Analysis:")
        print(result.pathway_actors.analysis)
        print("\n" + "=" * 80 + "\n")

        if result.pathway_actors.validation:
            validation = result.pathway_actors.validation
            print("Analysis Validation:")
            print(f"Status: {'COMPLETE' if validation.is_complete else 'INCOMPLETE'}")
            print(f"Feedback: {validation.feedback}")
            print("\n" + "=" * 80 + "\n")

    if result.user_questions:
        print("Questions (to enrich analysis):")
        for index, question in enumerate(result.user_questions, start=1):
            print(f"{index}. [P{question.priority}] {question.text}")
        print("\n" + "=" * 80 + "\n")

    if result.answered_questions:
        print("Answered questions:")
        for index, answered in enumerate(result.answered_questions, start=1):
            print(f"{index}. [{answered.source}] {answered.question.text}\n   -> {answered.answer}")
        print("\n" + "=" * 80 + "\n")

    print(f"Total messages exchanged: {len(result.messages)}")


def run_cli(database: str, description: str, model: str, api_base: str, api_key_env: str) -> bool:
    """
    Run the interactive creator agent from CLI arguments.

    Args:
        database: Path to the SQLite database
        description: Dataset description to analyze
        model: LLM model identifier
        api_base: Base URL for the LLM API
        api_key_env: Environment variable name containing the API key

    Returns:
        True if successful, False otherwise
    """
    try:
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise ValueError(f"Environment variable '{api_key_env}' is not set")

        os.environ["OPENAI_API_KEY"] = api_key

        print("Running agent with provided dataset description...")
        print(f"\nOriginal description:\n{description}")
        print("\n" + "=" * 80 + "\n")

        result = run_agent_interactive(database, description, model, api_base)
        print_result(result)
        return True
    except Exception as e:
        print(f"Error running creator agent: {e}", file=sys.stderr)
        return False


def main(argv: list[str] | None = None) -> int:
    """
    Main entry point for the CLI application.

    Args:
        argv: Command line arguments (defaults to sys.argv)

    Returns:
        Exit code (0 for success, 1 for failure)
    """
    parser = create_cli()
    args = parser.parse_args(argv)

    success = run_cli(
        database=args.database,
        description=args.description,
        model=args.model,
        api_base=args.api_base,
        api_key_env=args.api_key_env,
    )
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
