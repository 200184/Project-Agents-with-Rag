"""Automated tests for refund_agent_app.py. No API key needed.

A scripted fake LLM drives the real LangGraph workflow, so these tests check the
graph, tools, refund rules, human-approval pause and the Streamlit UI without
calling Gemini or Claude.

Run:
    pip install pytest
    pytest -v
"""
import json
import os
import sys
from pathlib import Path

os.environ["REFUND_AGENT_TODAY"] = "2026-12-16"  # sample orders are dated December 2026
for _key in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY"):
    os.environ.pop(_key, None)  # tests must never call a real model

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pytest  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langgraph.types import Command  # noqa: E402

import refund_agent_app as ra  # noqa: E402

APP = str(HERE / "refund_agent_app.py")


# ---------------------------------------------------------------- helpers
class ScriptedLLM:
    """Returns pre-written AI messages in order, in place of a real model."""

    def __init__(self, responses):
        self.responses = list(responses)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return self.responses.pop(0)


def tool_call(name, args, call_id="1"):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def run(responses, customer="CUST-1", decision=None, store=None):
    """Run one conversation turn; if the graph pauses for approval and a decision
    is given, resume with it. Returns (final_state, interrupt_or_None, store)."""
    store = store or ra.OrderStore()
    graph = ra.build_graph(ScriptedLLM(responses), store, ra.PolicyRetriever())
    cfg = {"configurable": {"thread_id": "test"}}
    state = graph.invoke({"messages": [("user", "refund please")], "customer_id": customer}, cfg)
    paused = state.get("__interrupt__")
    if paused and decision is not None:
        state = graph.invoke(Command(resume=decision), cfg)
    return state, paused, store


def result_of(state, tool_name):
    msg = next(m for m in state["messages"] if getattr(m, "name", None) == tool_name)
    return json.loads(msg.content)


def refund_request(order_id, **extra):
    return [tool_call("request_refund", {"order_id": order_id, "reason": "test", **extra}),
            AIMessage(content="done")]


# ---------------------------------------------------------------- RAG
@pytest.mark.parametrize("query,section", [
    ("item arrived broken and defective", "3. Defective items"),
    ("how long do I have to return headphones", "1. Return window"),
    ("clearance jacket", "4. Final sale items"),
    ("when will I get my money back", "6. Refund method and timing"),
    ("how long until my refund arrives", "6. Refund method and timing"),
    ("the screen came cracked", "3. Defective items"),
    ("my parcel hasn't arrived yet", "5. Orders not yet delivered"),
    ("can I get a refund twice", "8. Duplicate refunds"),
    ("who approves refunds", "7. Approval"),
])
def test_policy_search_finds_right_section(query, section):
    sections = [d.metadata["section"] for d in ra.PolicyRetriever().search(query)]
    assert section in sections


# ---------------------------------------------------------------- rules
@pytest.mark.parametrize("order_id,eligible", [
    ("ORD-1001", True),   # unopened electronics, 11 days
    ("ORD-1002", False),  # used, 73 days
    ("ORD-1003", False),  # final sale
    ("ORD-1004", True),   # defective
    ("ORD-1005", False),  # not delivered
])
def test_eligibility_rules(order_id, eligible):
    assert ra.check_eligibility(ra.OrderStore().orders[order_id]).eligible is eligible


def test_defect_report_overrides_final_sale():
    order = ra.OrderStore().orders["ORD-1003"]
    result = ra.check_eligibility(order, customer_reports_defect=True)
    assert result.eligible and result.refund_amount == 3999


def test_electronics_window_is_15_days(monkeypatch):
    order = ra.OrderStore().orders["ORD-1001"]  # delivered 2026-12-05
    monkeypatch.setenv("REFUND_AGENT_TODAY", "2026-12-21")  # 16 days later
    assert not ra.check_eligibility(order).eligible


def test_format_inr():
    assert ra.format_inr(10999) == "₹10,999"
    assert ra.format_inr(999) == "₹999"
    assert ra.format_inr(1234567.5) == "₹12,34,567.50"


# ---------------------------------------------------------------- human approval
def test_approved_refund_is_processed():
    state, paused, store = run(refund_request("ORD-1001"),
                               decision={"approved": True, "reviewer": "asha", "role": "agent"})
    assert paused[0].value["amount"] == 10999
    result = result_of(state, "request_refund")
    assert result["status"] == "refund_processed"
    assert result["amount_display"] == "₹10,999"
    assert store.orders["ORD-1001"]["refund_status"] == "processed"
    assert len(store.audit_log) == 1 and store.audit_log[0]["approver"] == "asha"


def test_rejected_refund_issues_nothing():
    state, _, store = run(refund_request("ORD-1001"), decision={"approved": False, "note": "suspicious"})
    assert result_of(state, "request_refund")["status"] == "rejected_by_reviewer"
    assert store.audit_log == []
    assert store.orders["ORD-1001"]["refund_status"] == "none"


def test_ineligible_refund_never_reaches_a_human():
    state, paused, store = run(refund_request("ORD-1002"))
    assert not paused
    assert result_of(state, "request_refund")["status"] == "rejected"
    assert store.audit_log == []


def test_refund_cannot_happen_twice():
    store = ra.OrderStore()
    run(refund_request("ORD-1001"), decision={"approved": True, "role": "agent"}, store=store)
    state, paused, store = run(refund_request("ORD-1001"), store=store)
    assert not paused
    assert result_of(state, "request_refund")["status"] == "rejected"
    assert len(store.audit_log) == 1


def test_high_value_refund_needs_supervisor():
    store = ra.OrderStore()
    store.orders["ORD-1005"].update(status="delivered", delivered_date="2026-12-14")  # ₹24,999

    state, paused, store = run(refund_request("ORD-1005"), decision={"approved": True, "role": "agent"},
                               store=store)
    assert paused[0].value["requires_supervisor"] is True
    assert result_of(state, "request_refund")["status"] == "escalated"
    assert store.audit_log == []

    state, _, store = run(refund_request("ORD-1005"), decision={"approved": True, "role": "supervisor"},
                          store=store)
    assert result_of(state, "request_refund")["status"] == "refund_processed"


# ---------------------------------------------------------------- security
def test_other_customers_order_is_hidden():
    state, paused, _ = run(refund_request("ORD-1004"), customer="CUST-1")  # belongs to CUST-2
    assert not paused
    assert "No order" in result_of(state, "request_refund")["error"]


def test_get_order_hides_other_customers_order():
    state, _, _ = run([tool_call("get_order", {"order_id": "ORD-1003"}), AIMessage(content="x")],
                      customer="CUST-1")
    assert result_of(state, "get_order") == {"error": "Order not found for this customer."}


def test_refund_amount_comes_from_the_order_not_the_model():
    # Even if the model invents extra arguments, the amount is taken from the order.
    state, paused, _ = run(refund_request("ORD-1001", amount=20000),
                           decision={"approved": True, "role": "agent"})
    assert paused[0].value["amount"] == 10999
    assert result_of(state, "request_refund")["amount"] == 10999


# ---------------------------------------------------------------- uploaded data
CUSTOM_CSV = """Order No,Customer,Product,Price,Category,Order Status,Delivery Date,Condition,Clearance
A-77,ravi@example.com,Bluetooth Speaker,"₹4,599",electronics,Delivered,10/12/2026,new,no
A-78,ravi@example.com,Yoga Mat,Rs. 1299,fitness,delivered,2026-11-01,used,no
A-79,meera@example.com,Mixer Grinder,"18,500",home,Completed,12-12-2026,damaged,
A-80,meera@example.com,Sunglasses,999,accessories,In Transit,,,yes
,nobody,Broken row,100,,,,,
""".encode()


def test_load_orders_csv_understands_common_formats():
    orders, warnings = ra.load_orders_csv(CUSTOM_CSV)
    assert set(orders) == {"A-77", "A-78", "A-79", "A-80"}
    assert len(warnings) == 1 and "Row 6" in warnings[0]  # the row without an order id
    a77 = orders["A-77"]
    assert a77["amount"] == 4599 and a77["delivered_date"] == "2026-12-10"  # dd/mm/yyyy
    assert a77["status"] == "delivered" and a77["condition"] == "unopened"
    assert orders["A-79"]["condition"] == "defective" and orders["A-79"]["amount"] == 18500
    assert orders["A-80"]["status"] == "shipped" and orders["A-80"]["final_sale"] is True


def test_load_orders_csv_rejects_missing_columns():
    with pytest.raises(ValueError, match="Missing required column"):
        ra.load_orders_csv(b"id,name\n1,Shoes\n")


def test_load_orders_csv_rejects_empty_file():
    with pytest.raises(ValueError):
        ra.load_orders_csv(b"order_id,customer_id,item,amount\n")


def test_sample_csv_round_trips():
    orders, warnings = ra.load_orders_csv(ra.sample_orders_csv())
    assert not warnings and len(orders) == 5
    assert ra.check_eligibility(orders["ORD-1001"]).eligible  # same results as the built-in sample


def test_pdf_policy_is_extracted_and_split_into_sections():
    text = ra.extract_policy_text("policy.pdf", ra.sample_policy_pdf())
    retriever = ra.PolicyRetriever(text, source="policy.pdf")
    sections = [d.metadata["section"] for d in retriever.docs]
    assert len(sections) == 8 and "3. Defective items" in sections
    assert "3. Defective items" in [d.metadata["section"] for d in retriever.search("my item arrived broken")]


def test_custom_pdf_policy_without_headings_is_chunked():
    pdf = ra.make_pdf("Returns", ["We accept returns within 10 days of delivery for unworn shoes. " * 20,
                                  "Refunds go back to UPI within 3 working days. " * 20])
    retriever = ra.PolicyRetriever(ra.extract_policy_text("returns.pdf", pdf))
    assert len(retriever.docs) >= 2
    assert "UPI" in retriever.search("how fast is the refund to upi")[0].page_content


def test_text_and_markdown_policies():
    md = b"# Policy\n## Returns\nReturn within 7 days.\n## Refunds\nRefunds take 2 days."
    assert [d.metadata["section"] for d in ra.PolicyRetriever(ra.extract_policy_text("p.md", md)).docs] == \
        ["Returns", "Refunds"]
    txt = b"RETURNS\nReturn within 7 days of delivery.\nREFUNDS\nRefunds take 2 days to arrive."
    assert [d.metadata["section"] for d in ra.PolicyRetriever(ra.extract_policy_text("p.txt", txt)).docs] == \
        ["RETURNS", "REFUNDS"]


def test_scanned_or_empty_pdf_gives_clear_error():
    with pytest.raises(ValueError, match="No text found"):
        ra.extract_policy_text("scan.pdf", ra.make_pdf("", []))
    with pytest.raises(ValueError, match="Could not read the PDF"):
        ra.extract_policy_text("broken.pdf", b"not a pdf at all")


def test_agent_works_end_to_end_with_uploaded_data():
    orders, _ = ra.load_orders_csv(CUSTOM_CSV)
    store = ra.OrderStore(orders)
    assert store.customers() == ["meera@example.com", "ravi@example.com"]
    # Mixer grinder: defective, ₹18,500 -> above the ₹15,000 limit -> needs a supervisor
    state, paused, store = run(refund_request("A-79", customer_reports_defect=True), customer="meera@example.com",
                               decision={"approved": True, "role": "supervisor", "reviewer": "lead"}, store=store)
    assert paused[0].value["requires_supervisor"] is True
    assert result_of(state, "request_refund")["status"] == "refund_processed"
    # Yoga mat was used -> refused; lower-case order id still found
    state, paused, _ = run(refund_request("a-78"), customer="ravi@example.com", store=store)
    assert not paused and result_of(state, "request_refund")["status"] == "rejected"


def test_rule_settings_change_the_decision():
    order = ra.OrderStore().orders["ORD-1001"]  # electronics, delivered 11 days ago
    assert ra.check_eligibility(order).eligible
    strict = ra.RefundRules(short_window_days=7)
    assert not ra.check_eligibility(order, rules=strict).eligible
    cheap_limit = ra.RefundRules(supervisor_threshold=5000)
    assert ra.check_eligibility(order, rules=cheap_limit).requires_supervisor


def test_demo_mode_finds_uploaded_order_ids():
    orders, _ = ra.load_orders_csv(CUSTOM_CSV)
    demo = ra.DemoLLM(list(orders))
    assert demo._find_order_ids("please refund a-77 thanks") == ["A-77"]


# ---------------------------------------------------------------- models
def test_build_llm_providers(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    assert type(ra.build_llm("gemini")).__name__ == "ChatGoogleGenerativeAI"
    assert type(ra.build_llm("claude")).__name__ == "ChatAnthropic"
    with pytest.raises(ValueError):
        ra.build_llm("unknown")


# ---------------------------------------------------------------- Streamlit UI (offline demo mode)
def chat_text(at):
    """All text shown inside chat bubbles, including the 'How I checked this' steps."""
    return " ".join(md.value for m in at.chat_message for md in m.markdown)


def start_app():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert at.sidebar.radio[0].value.startswith("Offline")  # no key -> demo mode
    return at


def test_ui_approve_flow():
    at = start_app()
    at.chat_input[0].set_value("I want to return my headphones, order ORD-1001").run()
    text = chat_text(at)
    assert "Refund request sent for approval" in text
    assert "Checked order ORD-1001" in text and "Eligible for ₹10,999" in text  # plain-English steps
    assert not at.json  # no raw JSON in the UI

    next(b for b in at.button if "Approve" in b.label).click().run()
    text = chat_text(at)
    assert "Refund issued" in text and "processed" in text and "₹10,999" in text
    assert "Refund request sent for approval" not in text
    assert not at.json


def test_ui_ineligible_order():
    at = start_app()
    at.chat_input[0].set_value("refund ORD-1002 please").run()
    text = chat_text(at)
    assert "isn't eligible" in text and "Not eligible" in text
    assert "Refund request sent for approval" not in text


def test_ui_suggestion_and_order_buttons():
    at = start_app()
    next(b for b in at.button if b.label.startswith("I want to return my Wireless Headphones")).click().run()
    assert "Refund request sent for approval" in chat_text(at)

    at = start_app()
    at.button(key="req_ORD-1002").click().run()  # "Request refund" on the order card
    assert "isn't eligible" in chat_text(at)
