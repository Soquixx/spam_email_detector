import streamlit as st
from model import train_model
from preprocess import preprocess

st.set_page_config(page_title="Spam Detector ", layout="centered", initial_sidebar_state="collapsed")

#  Hide Streamlit UI 
st.markdown("""
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
[data-testid="stToolbar"] {visibility: hidden;}
.stDeployButton {display: none;}
</style>
""", unsafe_allow_html=True)

# ------------------ Load CSS ------------------
with open("assets/styles.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ------------------ Load Model ------------------
model, vectorizer = train_model()

#  UI Layout 
st.markdown('<div class="container"><div class="window">', unsafe_allow_html=True)


st.markdown("""
<div class="title-bar">
    <span style="float: left;">📧 Spam Detector 98</span>
    <span style="float: right;">[ X ]</span>
    <div style="clear: both;"></div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="content">', unsafe_allow_html=True)

# System info line
st.markdown('<p style="font-size: 11px; color: #000080;">┌────────────────────────────────────────┐</p>', unsafe_allow_html=True)
st.markdown('<p style="font-size: 11px; color: #000080;">│          Email  Classification         │</p>', unsafe_allow_html=True)
st.markdown('<p style="font-size: 11px; color: #000080;">└────────────────────────────────────────┘</p>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Email input label
st.markdown('<p><strong>Enter email content to analyze:</strong></p>', unsafe_allow_html=True)


with st.form(key="spam_detector_form"):
    email = st.text_area(
        "", 
        key="email_input", 
        label_visibility="collapsed",
        placeholder="Paste email content here...",
        height=150
    )
    
    # Button row
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        submitted = st.form_submit_button("🔍 Analyze Email", use_container_width=True)
    
    if submitted:
        if email.strip() != "":
            # Process email
            clean = preprocess(email)
            vect = vectorizer.transform([clean])
            pred = model.predict(vect)[0]
            prob = model.predict_proba(vect)[0]
            
            # Results
            if pred == 1:
                st.markdown(f"""
                <div class="result">
                <strong>⚠️ DETECTION RESULT: SPAM</strong><br><br>
                Confidence: {prob[1]*100:.2f}%<br><br>
                Recommendation: Do not open links or reply to this email.
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result">
                <strong>✓ DETECTION RESULT: SAFE</strong><br><br>
                Confidence: {prob[0]*100:.2f}%<br><br>
                Recommendation: Email appears legitimate.
                </div>
                """, unsafe_allow_html=True)
        else:
            st.warning("⚠️ Please enter email content to analyze.")

# Status bar at bottom
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("""
<hr>
<div style="font-size: 11px; color: #000000; font-family: monospace;">
    <span>📊 Model: Spam Detection </span>
    <span style="float: right;">🔒 Secure Scan</span>
    <div style="clear: both;"></div>
</div>
""", unsafe_allow_html=True)

st.markdown('</div></div></div>', unsafe_allow_html=True)