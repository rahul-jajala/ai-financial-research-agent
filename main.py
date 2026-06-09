"""CLI entry point for the financial research agent."""

import sys
from pathlib import Path

from dotenv import load_dotenv

# Ensure src is on path when running from project root
sys.path.insert(0, str(Path(__file__).parent / "src"))

load_dotenv()

from financial_agent.runner import research_stock  # noqa: E402


def main():
    ticker = sys.argv[1] if len(sys.argv) > 1 else "RELIANCE.NS"
    print(f"\n{'=' * 60}")
    print(f"  Financial Research Agent - {ticker.upper()}")
    print(f"{'=' * 60}\n")

    def on_step(step):
        if step.step_type == "tool_call":
            print(f"Calling tool: {step.tool_name}")
            print(f"   Args: {step.tool_args}\n")
        elif step.step_type == "tool_result":
            print(f"Tool result received: {step.tool_name}")
            print(f"   Preview: {step.content_preview}...\n")
        elif step.step_type == "final_brief":
            print("INVESTMENT BRIEF\n")
            print(step.full_content)

    research_stock(ticker, stream=True, on_step=on_step)


if __name__ == "__main__":
    main()
