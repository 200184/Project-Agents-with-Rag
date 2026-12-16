# Refund Agent: LangGraph + LangChain + RAG + human approval

A customer-support agent that checks orders, answers from the refund policy (RAG),
decides eligibility with fixed rules in code, and **pauses for a human to approve**
before any refund is issued. Amounts are in INR (₹). Everything is in one file:
[`refund_agent_app.py`](refund_agent_app.py).

## Workflow
```
customer message -> agent (Gemini / Claude) -> tools -> agent -> ... -> reply
                                   |
              request_refund -> re-check rules in code -> interrupt() -> human reviewer
                                                           approve -> refund issued + audit log
                                                           reject  -> nothing issued
```
Tools: `get_order`, `search_refund_policy` (RAG), `check_refund_eligibility`, `request_refund`.
Refunds above ₹15,000 need a supervisor.

## Run
```bash
pip install -r requirements.txt
export GOOGLE_API_KEY=your-gemini-key
REFUND_AGENT_TODAY=2026-12-16 streamlit run refund_agent_app.py
```
No key? Choose **Offline demo** in the sidebar. For Claude, set `ANTHROPIC_API_KEY`.
`REFUND_AGENT_TODAY` pins the date so the sample orders fall inside their return windows.

Try as **CUST-1**: "Return my headphones, order ORD-1001" (eligible, goes to the Approval queue tab)
or "Refund ORD-1002" (used item, refused). As **CUST-2**: "ORD-1004 arrived broken" (defective, eligible).

## Tests
```bash
pip install pytest
pytest -v
```
`test_refund_agent.py` runs 28 tests without an API key. A scripted fake model drives the real
LangGraph workflow. The tests cover policy search, the refund rules, approve/reject, double refunds,
the supervisor limit, another customer's order, the refund amount, rupee formatting and the Streamlit UI.

## Settings (environment variables)
| Variable | Default |
|---|---|
| `GOOGLE_API_KEY` | Gemini API key |
| `GEMINI_MODEL` | `gemini-3.5-flash` |
| `GEMINI_THINKING_LEVEL` | model default (e.g. `low`) |
| `CLAUDE_MODEL` | `claude-opus-5-5` |
| `REFUND_AGENT_TODAY` | today's date |

## Deploy on Streamlit Community Cloud
New app → this repo, branch `main`, file `refund_agent_app.py`. Under Secrets add
`GOOGLE_API_KEY = "..."` and `REFUND_AGENT_TODAY = "2026-12-16"`.
