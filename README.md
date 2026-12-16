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
Refunds above ₹15,000 need a supervisor (changeable under **📏 Refund rules**).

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

## Use your own data
Open **📂 Your data** in the sidebar and upload either file or both. The app reloads with that data.
Remove a file to go back to the sample data. Both sample files can be downloaded there to see the format.

**Test files.** [`sample_data/`](sample_data) has a ready-made pair to try the uploads:
- `test_orders.csv`: 4 orders for 2 customers (`ravi@example.com`, `meera@example.com`). It uses different
  column names (Order No, Product, Price…), amounts like `₹4,599` and day-first dates, to show the flexible import.
- `test_refund_policy.pdf`: a 5-section policy (eligibility, electronics, damaged items, refund timelines, approvals).

With `REFUND_AGENT_TODAY=2026-12-16`, as **meera@example.com** "I want to return my Mixer Grinder, order A-79" is eligible
(defective, ₹18,500, so it needs a supervisor). As **ravi@example.com**, "Refund A-78" is refused (used item).

**Orders (CSV).** One row per order. Required columns: `order_id`, `customer_id`, `item`, `amount`.

| Column | Required | Also recognised as | Example values |
|---|---|---|---|
| `order_id` | yes | Order No, Order Number, ID | `ORD-1001`, `A-77` |
| `customer_id` | yes | Customer, Customer Name, Email | `CUST-1`, `ravi@example.com` |
| `item` | yes | Product, Product Name, Description | `Wireless Headphones` |
| `amount` | yes | Price, Total, Order Value | `10999`, `₹10,999`, `Rs. 1299` |
| `category` | no | Product Category, Type | `electronics` (gets the shorter window) |
| `status` | no | Order Status, Delivery Status | `delivered`, `shipped`, `in transit` |
| `delivered_date` | no | Delivery Date, Delivered On | `2026-12-05`, `05/12/2026` (day first) |
| `condition` | no | Item Condition | `unopened`, `used`, `defective`, `damaged` |
| `final_sale` | no | Clearance, Non Returnable | `yes` / `no` |
| `refund_status` | no | Refunded | blank = not refunded |

Rows with problems (no order ID, a bad amount or date, a duplicate ID) are skipped, and the sidebar says why.
Customers come from the file: pick one under **👤 Customer**.

**Refund policy (PDF, TXT or MD).** The text is split into sections by its headings, such as
`1. Returns`, `RETURNS` or Markdown `## Returns`. A file without headings is split into chunks. The assistant
searches these sections to answer questions. You can see how your file was split in the
**📊 Orders & refunds** tab. Scanned (image-only) PDFs have no text to read; use a text-based PDF or a .txt file.

**Refund rules.** Eligibility is decided in code using the numbers under **📏 Refund rules**: return window,
shorter window and its categories, defective-item window, supervisor limit and refund timing. When you
upload your own policy, set these to match it. The AI explains the policy, but these numbers decide.

## Tests
```bash
pip install pytest
pytest -v
```
`test_refund_agent.py` runs 40 tests without an API key. A scripted fake model drives the real
LangGraph workflow. The tests cover policy search, the refund rules, approve/reject, double refunds,
the supervisor limit, another customer's order, the refund amount, rupee formatting, CSV and PDF uploads,
rule settings and the Streamlit UI.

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
