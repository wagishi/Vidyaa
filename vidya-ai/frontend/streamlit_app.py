import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure sibling import works regardless of the current working directory
FRONTEND_DIR = Path(__file__).resolve().parent
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

from api_client import APIError, DEFAULT_API_BASE_URL, VidyaaAPIClient  # noqa: E402


st.set_page_config(
    page_title="Vidya AI — Student Intelligence",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

MIME_BY_EXT = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
}

RISK_BADGE_COLORS = {
    "Low": ("#065f46", "#d1fae5"),
    "Medium": ("#92400e", "#fef3c7"),
    "High": ("#991b1b", "#fee2e2"),
    "Insufficient Data": ("#374151", "#f3f4f6"),
}

STARTER_PROMPTS = {
    "student": [
        "What is my current attendance percentage?",
        "Am I at risk of an attendance shortage?",
        "Summarize the attendance policy from school documents.",
    ],
    "parent": [
        "How is my child's attendance right now?",
        "Is my child at risk of falling below 75% attendance?",
        "Submit a support request to the teacher about absences.",
    ],
    "teacher": [
        "Which students currently have high attendance risk?",
        "Give me an attendance summary for our students.",
        "What does our uploaded attendance policy say?",
    ],
    "principal": [
        "Give me a school-wide attendance risk overview.",
        "Which students need immediate attendance follow-up?",
        "Summarize any institution-wide policy documents.",
    ],
}

st.markdown(
    """
    <style>
      .vidya-hero {
        padding: 1rem 1.25rem;
        border-radius: 0.75rem;
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        color: #f8fafc;
        margin-bottom: 1rem;
      }
      .vidya-hero h2 { margin: 0; font-size: 1.5rem; }
      .vidya-hero p { margin: 0.25rem 0 0 0; opacity: 0.9; font-size: 0.95rem; }
      .vidya-badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.85rem;
      }
      .vidya-citation {
        display: inline-block;
        margin: 0.2rem 0.3rem 0.2rem 0;
        padding: 0.2rem 0.55rem;
        border-radius: 0.45rem;
        background: #eff6ff;
        color: #1e40af;
        border: 1px solid #bfdbfe;
        font-size: 0.8rem;
      }
      @media (max-width: 768px) {
        .vidya-hero h2 { font-size: 1.2rem; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_client() -> VidyaaAPIClient:
    if "api_url" not in st.session_state:
        st.session_state["api_url"] = DEFAULT_API_BASE_URL
    return VidyaaAPIClient(base_url=st.session_state["api_url"])


def clear_session() -> None:
    for key in (
        "access_token",
        "current_user",
        "active_conversation_id",
        "pending_prompt",
    ):
        st.session_state.pop(key, None)


def handle_api_error(err: APIError, *, force_logout_on_401: bool = True) -> None:
    if err.status_code == 401 and force_logout_on_401:
        clear_session()
        st.session_state["auth_notice"] = (
            "Your session has expired or is invalid. Please sign in again."
        )
        st.rerun()
    elif err.status_code == 403:
        st.error(f"Access denied: {err.detail}")
    elif err.status_code == 429:
        st.warning(f"Rate limit reached: {err.detail}")
    elif err.status_code == 503:
        st.warning(f"Service unavailable: {err.detail}")
    elif err.status_code == 504:
        st.warning(f"Request timed out: {err.detail}")
    else:
        st.error(err.detail)


def risk_badge_html(category: str) -> str:
    fg, bg = RISK_BADGE_COLORS.get(category, ("#374151", "#f3f4f6"))
    return (
        f'<span class="vidya-badge" style="color:{fg};background:{bg};">'
        f"{category}</span>"
    )


def format_file_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def render_citations(sources: list[dict]) -> None:
    if not sources:
        return
    pills = []
    for src in sources:
        label = src["filename"]
        if src.get("page_number") is not None:
            label += f", p. {src['page_number']}"
        sim = src.get("similarity")
        if sim is not None:
            label += f" ({sim:.2f})"
        pills.append(f'<span class="vidya-citation">📄 {label}</span>')
    st.markdown("**Sources:** " + " ".join(pills), unsafe_allow_html=True)


# -------------------------
# Authentication View
# -------------------------
def render_auth_view(client: VidyaaAPIClient) -> None:
    st.markdown(
        """
        <div class="vidya-hero">
          <h2>🎓 Vidya AI — Student Intelligence & Learning Assistant</h2>
          <p>Sign in with your school account to view attendance, risk analytics, documents, and the role-aware AI assistant.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.get("auth_notice"):
        st.warning(st.session_state.pop("auth_notice"))

    left, center, right = st.columns([1, 1.4, 1])
    with center:
        login_tab, register_tab = st.tabs(["Sign In", "Create Demo Account"])

        with login_tab:
            with st.form("login_form"):
                username = st.text_input("Username", placeholder="e.g. teacher_sharma")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Sign In", use_container_width=True)

            if submitted:
                if not username.strip() or not password:
                    st.error("Please enter both your username and password.")
                else:
                    with st.spinner("Signing in..."):
                        try:
                            data = client.login(username.strip(), password)
                            token = data["access_token"]
                            profile = client.get_me(token)
                            st.session_state["access_token"] = token
                            st.session_state["current_user"] = profile
                            st.rerun()
                        except APIError as err:
                            handle_api_error(err, force_logout_on_401=False)

        with register_tab:
            st.caption(
                "Self-registration is available for Student and Parent accounts. "
                "Teacher and Principal accounts are provisioned by the school."
            )
            with st.form("register_form"):
                reg_name = st.text_input("Full Name")
                reg_username = st.text_input("Username (min 3 characters)")
                reg_password = st.text_input("Password (min 8 characters)", type="password")
                reg_role = st.selectbox("Role", ["student", "parent"])
                reg_submit = st.form_submit_button("Register", use_container_width=True)

            if reg_submit:
                if not reg_name.strip() or len(reg_username.strip()) < 3 or len(reg_password) < 8:
                    st.error("Enter a name, a 3+ character username, and an 8+ character password.")
                else:
                    with st.spinner("Creating account..."):
                        try:
                            client.register(
                                name=reg_name.strip(),
                                username=reg_username.strip(),
                                password=reg_password,
                                role=reg_role,
                            )
                            st.success("Account created! Switch to the Sign In tab to log in.")
                        except APIError as err:
                            handle_api_error(err, force_logout_on_401=False)

        with st.expander("Backend connection settings"):
            st.caption(f"Connected API: `{st.session_state['api_url']}`")
            new_url = st.text_input("API Base URL", value=st.session_state["api_url"])
            if st.button("Update URL"):
                st.session_state["api_url"] = new_url.rstrip("/")
                st.rerun()


# -------------------------
# Role-Based Dashboard View
# -------------------------
def _load_risk_safely(
    client: VidyaaAPIClient, token: str, student_id: int
) -> tuple[dict | None, str | None]:
    try:
        return client.get_attendance_risk(token, student_id), None
    except APIError as err:
        if err.status_code == 401:
            handle_api_error(err)
        return None, err.detail


def render_dashboard_view(
    client: VidyaaAPIClient, token: str, user: dict
) -> None:
    role = user["role"].lower()
    st.markdown(
        f"""
        <div class="vidya-hero">
          <h2>Welcome back, {user['name']}</h2>
          <p>Role: <strong>{role.capitalize()}</strong> &middot; Live data from the Vidya AI backend</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.spinner("Loading authorized student records..."):
        try:
            students = client.list_students(token)
        except APIError as err:
            handle_api_error(err)
            return

    if not students:
        st.info(
            "No student profile is linked to this account yet. "
            "If you just registered a new account, ask an administrator to link your profile."
        )
        return

    if role == "student":
        student = students[0]
        try:
            attendance = client.get_student_attendance(token, student["id"])
        except APIError as err:
            handle_api_error(err)
            return
        risk, risk_err = _load_risk_safely(client, token, student["id"])

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Class", attendance["class_name"])
        c2.metric("Attendance", f"{attendance['attendance_percentage']:.2f}%")
        c3.metric("Present", attendance["present"])
        c4.metric("Absent", attendance["absent"])

        st.divider()
        if risk:
            st.warning(
                "Experimental ML Notice: Risk predictions come from a synthetic/demo "
                "model and are not validated on real historical school outcomes."
            )
            st.markdown(
                f"**Current Risk Category:** {risk_badge_html(risk['risk_category'])}",
                unsafe_allow_html=True,
            )
            if risk.get("risk_probability") is not None:
                st.write(f"**High-Risk Probability:** {risk['risk_probability'] * 100:.1f}%")
            if risk.get("confidence") is not None:
                st.write(f"**Model Confidence:** {risk['confidence'] * 100:.1f}%")
            st.write(f"**Recommendation:** {risk['recommendation']}")
            if risk.get("main_factors"):
                st.markdown("**Main Contributing Factors**")
                for factor in risk["main_factors"]:
                    st.markdown(f"- {factor}")
        elif risk_err:
            st.info(f"Attendance risk unavailable: {risk_err}")

    elif role == "parent":
        selected_label = st.selectbox(
            "Select linked child",
            options=[f"{s['name']} (Class {s['class_name']})" for s in students],
        )
        selected_idx = [
            f"{s['name']} (Class {s['class_name']})" for s in students
        ].index(selected_label)
        child = students[selected_idx]

        try:
            attendance = client.get_parent_attendance(token, child["id"])
        except APIError as err:
            handle_api_error(err)
            return
        risk, risk_err = _load_risk_safely(client, token, child["id"])

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Child", attendance["student_name"])
        c2.metric("Attendance", f"{attendance['attendance_percentage']:.2f}%")
        c3.metric("Classes Attended", attendance["present"])
        c4.metric("Classes Missed", attendance["absent"])

        st.divider()
        if risk:
            st.warning(
                "Experimental ML Notice: Risk predictions come from a synthetic/demo "
                "model and are not validated on real historical school outcomes."
            )
            st.markdown(
                f"**Risk Category:** {risk_badge_html(risk['risk_category'])}",
                unsafe_allow_html=True,
            )
            if risk.get("risk_probability") is not None:
                st.write(f"**High-Risk Probability:** {risk['risk_probability'] * 100:.1f}%")
            if risk.get("confidence") is not None:
                st.write(f"**Model Confidence:** {risk['confidence'] * 100:.1f}%")
            st.write(f"**Recommendation:** {risk['recommendation']}")
            if risk.get("main_factors"):
                st.markdown("**Main Contributing Factors**")
                for factor in risk["main_factors"]:
                    st.markdown(f"- {factor}")
        elif risk_err:
            st.info(f"Attendance risk unavailable: {risk_err}")

    else:  # teacher or principal
        st.warning(
            "Experimental ML Notice: Risk categories below are generated by a "
            "synthetic/demo model and must not be treated as real-world validated predictions."
        )
        rows = []
        model_errors = 0
        with st.spinner("Loading attendance and risk metrics..."):
            for s in students:
                try:
                    att = client.get_student_attendance(token, s["id"])
                except APIError as err:
                    handle_api_error(err)
                    return
                risk, risk_err = _load_risk_safely(client, token, s["id"])
                if risk_err:
                    model_errors += 1
                rows.append(
                    {
                        "ID": s["id"],
                        "Student": s["name"],
                        "Class": s["class_name"],
                        "Total Classes": att["total_classes"],
                        "Present": att["present"],
                        "Absent": att["absent"],
                        "Attendance %": att["attendance_percentage"],
                        "Risk Category": risk["risk_category"] if risk else "Unavailable",
                        "High-Risk Prob %": (
                            round(risk["risk_probability"] * 100, 1)
                            if risk and risk.get("risk_probability") is not None
                            else None
                        ),
                        "Confidence %": (
                            round(risk["confidence"] * 100, 1)
                            if risk and risk.get("confidence") is not None
                            else "—"
                        ),
                    }
                )

        if model_errors:
            st.info(
                "Some risk predictions could not be loaded. Run "
                "`python -m app.ml.train` on the backend if the model artifact is missing."
            )

        df = pd.DataFrame(rows)
        avg_att = float(df["Attendance %"].mean()) if not df.empty else 0.0
        high_count = int((df["Risk Category"] == "High").sum())
        med_count = int((df["Risk Category"] == "Medium").sum())
        low_count = int((df["Risk Category"] == "Low").sum())

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Students", len(df))
        c2.metric("Avg Attendance", f"{avg_att:.1f}%")
        c3.metric("High Risk", high_count)
        c4.metric("Medium Risk", med_count)
        c5.metric("Low Risk", low_count)

        st.subheader("Attendance Percentage by Student")
        st.bar_chart(df.set_index("Student")["Attendance %"])

        st.subheader("Student Overview")
        filter_risk = st.multiselect(
            "Filter by risk category",
            options=sorted(df["Risk Category"].unique().tolist()),
            default=sorted(df["Risk Category"].unique().tolist()),
        )
        filtered = df[df["Risk Category"].isin(filter_risk)] if filter_risk else df
        st.dataframe(filtered, use_container_width=True, hide_index=True)


# -------------------------
# Attendance Analytics View
# -------------------------
def render_analytics_view(
    client: VidyaaAPIClient, token: str, user: dict
) -> None:
    st.header("Attendance Analytics & Risk Prediction")
    st.warning(
        "Experimental Demo Model: Predictions are produced by a scikit-learn model "
        "trained on synthetic/demo data (`is_synthetic_demo_model=true`). They are "
        "not validated on real historical student outcomes."
    )

    try:
        students = client.list_students(token)
    except APIError as err:
        handle_api_error(err)
        return

    if not students:
        st.info("No students are available for this account.")
        return

    options = {f"{s['name']} (Class {s['class_name']})": s for s in students}
    selected_label = st.selectbox("Select student", list(options.keys()))
    student = options[selected_label]

    with st.spinner("Running attendance risk prediction..."):
        try:
            risk = client.get_attendance_risk(token, student["id"])
        except APIError as err:
            handle_api_error(err)
            return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Attendance %", f"{risk['attendance_percentage']:.2f}%")
    c2.metric("Recent 7-Class %", f"{risk['recent_attendance_percentage']:.2f}%")
    c3.metric("Recent Trend", f"{risk['recent_trend']:+.2f} pts")
    c4.metric("Consecutive Absences", risk["consecutive_absences"])

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Total Classes", risk["total_classes"])
    c6.metric("Attended", risk["classes_attended"])
    c7.metric("Missed", risk["classes_missed"])
    c8.metric("Max Absence Streak", risk["max_consecutive_absences"])

    st.divider()
    left, right = st.columns([1.1, 1])
    with left:
        st.markdown(
            f"### Risk Category: {risk_badge_html(risk['risk_category'])}",
            unsafe_allow_html=True,
        )
        if risk.get("risk_probability") is not None:
            st.write(f"**High-Risk Probability:** {risk['risk_probability'] * 100:.1f}%")
        if risk.get("confidence") is not None:
            st.write(f"**Model Confidence (predicted class):** {risk['confidence'] * 100:.1f}%")
        if risk.get("model_name"):
            st.caption(f"Model: `{risk['model_name']}` (synthetic demo)")

        st.markdown("**Main Contributing Factors**")
        for factor in risk["main_factors"]:
            st.markdown(f"- {factor}")

        st.info(f"**Recommendation:** {risk['recommendation']}")

    with right:
        probs = risk.get("class_probabilities")
        if probs:
            st.subheader("Class Probabilities")
            prob_df = pd.DataFrame(
                [
                    {"Risk Class": k, "Probability (%)": round(v * 100, 1)}
                    for k, v in probs.items()
                ]
            ).set_index("Risk Class")
            st.bar_chart(prob_df)
        else:
            st.info("Insufficient data to display probability distribution.")


# -------------------------
# AI Assistant View
# -------------------------
def render_assistant_view(
    client: VidyaaAPIClient, token: str, user: dict
) -> None:
    st.header("AI Assistant")
    st.caption(
        f"Role-aware Gemini assistant signed in as **{user['name']}** "
        f"(`{user['role']}`). All data lookups enforce backend permissions."
    )

    try:
        conversations = client.list_conversations(token)
    except APIError as err:
        handle_api_error(err)
        return

    active_id = st.session_state.get("active_conversation_id")
    conv_col, actions_col = st.columns([3, 1.5])
    with conv_col:
        conv_labels: dict[str, int | None] = {"➕ New Conversation": None}
        for c in conversations:
            conv_labels[f"#{c['id']} — {c['title']}"] = c["id"]

        label_list = list(conv_labels.keys())
        default_idx = 0
        if active_id is not None:
            for idx, lbl in enumerate(label_list):
                if conv_labels[lbl] == active_id:
                    default_idx = idx
                    break

        chosen_label = st.selectbox(
            "Conversation",
            options=label_list,
            index=default_idx,
        )
        chosen_id = conv_labels[chosen_label]
        if chosen_id != active_id:
            st.session_state["active_conversation_id"] = chosen_id
            active_id = chosen_id

    with actions_col:
        st.write("")
        st.write("")
        b1, b2 = st.columns(2)
        if b1.button("New Chat", use_container_width=True):
            st.session_state["active_conversation_id"] = None
            st.rerun()
        if active_id is not None and b2.button("Delete", use_container_width=True):
            try:
                client.delete_conversation(token, active_id)
                st.session_state["active_conversation_id"] = None
                st.success("Conversation deleted.")
                st.rerun()
            except APIError as err:
                handle_api_error(err)

    # Display conversation history from backend
    messages: list[dict] = []
    if active_id is not None:
        try:
            messages = client.get_conversation_messages(token, active_id)
        except APIError as err:
            handle_api_error(err)
            return

    if not messages:
        st.caption("Try a starter question:")
        prompts = STARTER_PROMPTS.get(user["role"].lower(), STARTER_PROMPTS["student"])
        cols = st.columns(len(prompts))
        for col, prompt in zip(cols, prompts):
            if col.button(prompt, use_container_width=True):
                st.session_state["pending_prompt"] = prompt
                st.rerun()

    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if msg.get("tools_used"):
                    st.caption("Tools used: " + ", ".join(f"`{t}`" for t in msg["tools_used"]))
                render_citations(msg.get("sources") or [])

    if st.session_state.get("last_chat_notice"):
        st.info(st.session_state.pop("last_chat_notice"))

    user_prompt = st.chat_input("Ask Vidya AI about attendance, risk analytics, or uploaded documents...")
    if not user_prompt and st.session_state.get("pending_prompt"):
        user_prompt = st.session_state.pop("pending_prompt")

    if user_prompt:
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking with Vidya AI..."):
                try:
                    reply = client.chat(
                        token=token,
                        message=user_prompt,
                        conversation_id=active_id,
                    )
                    st.session_state["active_conversation_id"] = reply["conversation_id"]
                    st.markdown(reply["reply"])
                    if reply.get("no_relevant_documents_found"):
                        st.session_state["last_chat_notice"] = (
                            "No matching passages were found in your accessible documents."
                        )
                    if reply.get("tools_used"):
                        st.caption(
                            "Tools used: " + ", ".join(f"`{t}`" for t in reply["tools_used"])
                        )
                    render_citations(reply.get("sources") or [])
                    st.rerun()
                except APIError as err:
                    handle_api_error(err)


# -------------------------
# Documents (RAG) View
# -------------------------
def render_documents_view(
    client: VidyaaAPIClient, token: str, user: dict
) -> None:
    st.header("Documents & Knowledge Base (RAG)")
    st.caption(
        "Upload PDF, DOCX, or TXT files so the AI assistant can answer questions "
        "grounded in your documents with page citations."
    )

    is_staff = user["role"].lower() in {"teacher", "principal"}

    with st.expander("Upload a new document", expanded=True):
        uploaded_file = st.file_uploader(
            "Choose a PDF, DOCX, or TXT file",
            type=["pdf", "docx", "txt"],
        )
        visibility = "private"
        if is_staff:
            visibility = st.selectbox(
                "Visibility",
                options=["private", "institution"],
                help="'private' is visible only to you; 'institution' is visible to all users.",
            )
        else:
            st.caption("Uploaded files are saved as **private** (visible only to your account).")

        if st.button("Upload & Index Document", disabled=uploaded_file is None):
            ext = Path(uploaded_file.name).suffix.lower()
            content_type = uploaded_file.type or MIME_BY_EXT.get(ext, "application/octet-stream")
            with st.spinner("Uploading, extracting text, and indexing embeddings..."):
                try:
                    doc = client.upload_document(
                        token=token,
                        filename=uploaded_file.name,
                        content_bytes=uploaded_file.getvalue(),
                        content_type=content_type,
                        visibility=visibility,
                    )
                    st.success(
                        f"Indexed **{doc['original_filename']}** "
                        f"({doc['chunk_count']} chunk(s), visibility: `{doc['visibility']}`)."
                    )
                    st.rerun()
                except APIError as err:
                    handle_api_error(err)

    st.subheader("Accessible Documents")
    try:
        docs = client.list_documents(token)
    except APIError as err:
        handle_api_error(err)
        return

    if not docs:
        st.info("No documents uploaded yet.")
        return

    for doc in docs:
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([3, 1.2, 1.2, 1])
            c1.markdown(f"**📄 {doc['original_filename']}**")
            c1.caption(
                f"Type: `{doc['mime_type']}` · Size: {format_file_size(doc['file_size'])} · "
                f"Chunks: {doc['chunk_count']}"
            )
            c2.markdown(f"Visibility: `{doc['visibility']}`")
            c3.caption(str(doc["created_at"])[:19].replace("T", " "))

            can_delete = (
                doc["owner_id"] == user["id"]
                or user["role"].lower() == "principal"
            )
            if can_delete and c4.button("Delete", key=f"del_doc_{doc['id']}", use_container_width=True):
                try:
                    client.delete_document(token, doc["id"])
                    st.success(f"Deleted {doc['original_filename']}.")
                    st.rerun()
                except APIError as err:
                    handle_api_error(err)


# -------------------------
# Application Entry Point
# -------------------------
def main() -> None:
    client = get_client()
    token = st.session_state.get("access_token")

    if not token:
        render_auth_view(client)
        return

    # Always verify active JWT against /api/auth/me
    try:
        user = client.get_me(token)
        st.session_state["current_user"] = user
    except APIError as err:
        handle_api_error(err)
        return

    with st.sidebar:
        st.markdown("## 🎓 Vidya AI")
        st.markdown(f"**{user['name']}**")
        st.caption(f"@{user['username']} · Role: `{user['role']}`")
        st.divider()

        page = st.radio(
            "Navigation",
            options=[
                "Dashboard",
                "AI Assistant",
                "Attendance Analytics",
                "Documents",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        st.caption(f"Backend: `{st.session_state['api_url']}`")
        if st.button("Log Out", use_container_width=True):
            clear_session()
            st.rerun()

    if page == "Dashboard":
        render_dashboard_view(client, token, user)
    elif page == "AI Assistant":
        render_assistant_view(client, token, user)
    elif page == "Attendance Analytics":
        render_analytics_view(client, token, user)
    elif page == "Documents":
        render_documents_view(client, token, user)


if __name__ == "__main__":
    main()
