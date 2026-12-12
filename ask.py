"""Ask one question from the terminal: python ask.py "Which genre sells best?" """

import sys

from dotenv import load_dotenv

from agent import create_agent, get_database


def main() -> None:
    load_dotenv()
    question = " ".join(sys.argv[1:]) or input("Your question: ")
    agent = create_agent(get_database())

    def on_step(kind: str, data: dict) -> None:
        if kind == "tool_call" and data["name"] == "run_sql":
            print(f"\n-- {data['input']['purpose']}\n{data['input']['sql']}")
        elif kind == "tool_result" and data["is_error"]:
            print(f"   ! {data['output'][:200]}")

    result = agent.ask(question, on_step=on_step)
    print(f"\n{result.answer}")
    print(f"\n({result.turns} turns, {result.input_tokens:,} input / {result.output_tokens:,} output tokens)")


if __name__ == "__main__":
    main()
