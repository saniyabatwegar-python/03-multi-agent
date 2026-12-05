import json
import os
from dataclasses import dataclass, field
from typing import List
from dotenv import load_dotenv
from groq import Groq

load_dotenv()


@dataclass
class WorkflowState:
    task: str
    research_notes: str = ""
    draft_summary: str = ""
    review_feedback: str = ""
    approved: bool = False
    iteration: int = 0
    max_iterations: int = 2
    trace: List[dict] = field(default_factory=list)

    def log_step(self, actor: str, action: str, detail: str) -> None:
        self.trace.append({
            "step": len(self.trace) + 1,
            "iteration": self.iteration,
            "actor": actor,
            "action": action,
            "detail": detail,
        })


class MultiAgentCoordinator:
    def __init__(self, model: str = "openai/gpt-oss-20b") -> None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is missing. Set it in your .env file.")
        self.client = Groq(api_key=api_key)
        self.model = model

    def _call_llm(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return (response.choices[0].message.content or "").strip()

    def run_researcher_agent(self, state: WorkflowState) -> None:
        system_prompt = (
            "You are the Researcher Agent. Your only job is to extract accurate, "
            "concise bullet points covering key facts, operational reasons, and practical "
            "considerations for the user's task. Do not write the final polished article."
        )
        prompt = f"Task: {state.task}"
        if state.review_feedback:
            prompt += f"\n\nPrevious Reviewer Feedback to address:\n{state.review_feedback}"

        notes = self._call_llm(system_prompt, prompt, temperature=0.2)
        state.research_notes = notes
        state.log_step("ResearcherAgent", "GENERATED_NOTES", notes)

    def run_editor_reviewer_agent(self, state: WorkflowState) -> None:
        system_prompt = (
            "You are the Editor & Reviewer Agent. Given a task and raw research notes, "
            "write a clear, beginner-friendly summary and evaluate whether it is complete, "
            "accurate, and easy to read.\n"
            "Respond ONLY in valid JSON with this exact schema:\n"
            "{\n"
            '  "approved": true or false,\n'
            '  "summary": "clear summary text",\n'
            '  "feedback": "short note on what is good or what needs improvement"\n'
            "}"
        )
        prompt = (
            f"Task: {state.task}\n\n"
            f"Research Notes:\n{state.research_notes}"
        )
        raw = self._call_llm(system_prompt, prompt, temperature=0.2)

        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:].strip()

        try:
            parsed = json.loads(cleaned)
            state.draft_summary = str(parsed.get("summary", cleaned)).strip()
            state.review_feedback = str(parsed.get("feedback", "")).strip()
            state.approved = bool(parsed.get("approved", False))
        except json.JSONDecodeError:
            state.draft_summary = cleaned
            state.review_feedback = "Non-JSON response received; accepting draft on fallback."
            state.approved = True

        status = "APPROVED" if state.approved else "NEEDS_REVISION"
        state.log_step(
            "EditorReviewerAgent",
            status,
            f"Feedback: {state.review_feedback} | Draft: {state.draft_summary}",
        )

    def execute(self, task: str, max_iterations: int = 2) -> WorkflowState:
        state = WorkflowState(task=task, max_iterations=max_iterations)
        state.log_step("Coordinator", "START_WORKFLOW", f"Task received: {task}")

        while state.iteration < state.max_iterations:
            state.iteration += 1
            state.log_step("Coordinator", "DELEGATE_RESEARCH", f"Starting iteration {state.iteration}")
            self.run_researcher_agent(state)

            state.log_step("Coordinator", "DELEGATE_REVIEW", "Passing notes to Editor/Reviewer")
            self.run_editor_reviewer_agent(state)

            if state.approved:
                state.log_step("Coordinator", "COMPLETE", "Draft approved by Editor/Reviewer.")
                break

        if not state.approved:
            state.log_step(
                "Coordinator",
                "MAX_ITERATIONS_REACHED",
                f"Stopped after {state.max_iterations} iterations to prevent infinite loops.",
            )

        return state


if __name__ == "__main__":
    sample_task = (
        "Explain why a small cold-drink factory needs clean water storage "
        "and basic hygiene checks."
    )
    coordinator = MultiAgentCoordinator()
    result = coordinator.execute(sample_task, max_iterations=2)

    print("=== EXECUTION TRACE ===")
    for entry in result.trace:
        print(
            f"[Step {entry['step']} | Iter {entry['iteration']} | {entry['actor']}] "
            f"{entry['action']}: {entry['detail']}\n"
        )

    print("=== FINAL OUTPUT ===")
    print(result.draft_summary)
