# L3-01: Multi-Agent System

Two-agent Python workflow with ResearcherAgent, EditorReviewerAgent, WorkflowState, and MultiAgentCoordinator.

## Architecture
- WorkflowState tracks task, research notes, draft summary, review feedback, iteration count, max_iterations, and step trace.
- ResearcherAgent extracts structured bullet notes and uses review feedback on retry.
- EditorReviewerAgent produces a beginner-friendly summary and returns JSON with approved, summary, and feedback.
- MultiAgentCoordinator orchestrates handoffs and stops at max_iterations to prevent infinite loops.

## Setup and Run
1. Create and activate .venv, then install dependencies from requirements.txt.
2. Add GROQ_API_KEY to .env (see .env.example).
3. Run $env:PYTHONUTF8 = "1", then run python agent_system.py.
