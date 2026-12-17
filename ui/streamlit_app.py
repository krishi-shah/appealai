"""AppealAI demo UI. Talks only to the API."""

import json
import os
from pathlib import Path

import httpx
import streamlit as st

API = os.environ.get("APPEALAI_API_URL", "http://localhost:8000")
DEMO_DIR = Path(os.environ.get("APPEALAI_DEMO_DIR", "data/demo"))
STEPS = {
    "classify": "Reading the denial",
    "plan": "Finding policy criteria",
    "retrieve": "Gathering evidence",
    "draft": "Drafting the letter",
    "verify": "Checking every citation",
}

st.set_page_config(page_title="AppealAI", layout="wide")
st.warning(
    "Research demo. This is not medical, legal or insurance advice. Demo denial letters are synthetic."
)
st.title("AppealAI")
st.caption(
    "Drafts an appeal where every claim cites its source, then checks those citations before showing it."
)

demos = sorted(DEMO_DIR.glob("*.json")) if DEMO_DIR.exists() else []
if demos:
    choice = st.selectbox("Load a synthetic demo case", ["(none)"] + [p.stem for p in demos])
    if choice != "(none)" and st.session_state.get("loaded") != choice:
        demo = json.loads((DEMO_DIR / f"{choice}.json").read_text(encoding="utf-8"))
        st.session_state.update(denial=demo["letter"], summary=demo["case_summary"], loaded=choice)

left, right = st.columns(2)
denial = left.text_area("Denial letter", key="denial", height=300)
summary = right.text_area("Case summary", key="summary", height=300)

if st.button("Draft appeal", type="primary", disabled=not (denial.strip() and summary.strip())):
    result, error = None, None
    with st.status("Working...", expanded=True) as status:
        try:
            with httpx.stream(
                "POST",
                f"{API}/v1/appeals/stream",
                json={"denial_letter": denial, "case_summary": summary},
                timeout=httpx.Timeout(10, read=900),
            ) as r:
                if r.status_code != 200:
                    r.read()
                    try:
                        error = r.json().get("detail", r.text)
                    except ValueError:
                        error = f"The API answered {r.status_code}: {r.text[:200]}"
                for line in r.iter_lines():
                    if not line.startswith("data: "):
                        continue
                    event = json.loads(line[6:])
                    if event["type"] == "step":
                        st.write(STEPS.get(event["step"], event["step"]))
                    elif event["type"] == "result":
                        result = event["result"]
                    else:
                        error = event["detail"]
        except httpx.HTTPError as e:
            error = (
                f"Could not reach the API ({e.__class__.__name__}). It may still be starting, or its database "
                "or model server may be down."
            )
        status.update(label="Done" if result else "Failed", state="complete" if result else "error")

    if error:
        st.error(error)
    if result:
        v = result["verification"]
        if v["passed"]:
            st.success(f"Verified: every citation and quote checked ({result['drafts']} draft(s)).")
        else:
            st.error("Not verified. Read the problems below before using any of this text.")
        if result["error"]:
            st.error(result["error"])
        letter_col, side = st.columns([3, 2])
        with letter_col:
            st.subheader("Draft letter")
            st.text(result["letter_text"])
            st.download_button("Download letter", result["letter_text"], file_name="appeal_draft.txt")
        with side:
            st.subheader("Citations")
            for c in result["citations"]:
                with st.expander(
                    f"{c['evidence_id']}: {c['source'].get('header') or c['source'].get('from', '')}"
                ):
                    st.text(c["text"])
                    if c["source"].get("url"):
                        st.write(c["source"]["url"])
            st.subheader("Checks")
            required = v["criteria_required"]
            st.write(
                f"Policy criteria covered: {len(v['criteria_covered'])} of {len(required)}"
                if required
                else "Policy criteria: none matched"
            )
            for p in v["problems"]:
                st.text(f"- {p['message']}")
            if result["unresolved"]:
                st.subheader("Not supported")
                for u in result["unresolved"]:
                    st.text(f"- {u}")
            st.write(f"Denial type: {result['review_type'].replace('_', ' ')}")
            if result.get("overturn_probability") is not None:
                st.write(f"Estimated chance of overturn: {result['overturn_probability']:.0%}")
                st.caption(
                    "A model estimate from past California reviews. It is not a prediction for your case."
                )
