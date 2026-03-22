import streamlit as st
import pandas as pd
from datetime import datetime
from sqlalchemy import create_engine, text
from urllib.parse import quote_plus
import os
import json

st.set_page_config(
    page_title="Face Tracker Dashboard",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

@st.cache_resource
def load_config():
    with open("config.json") as f:
        return json.load(f)

@st.cache_resource
def get_engine():
    cfg = load_config()["database"]
    password = quote_plus(cfg["password"])
    url = f"postgresql://{cfg['user']}:{password}@{cfg['host']}:{cfg['port']}/{cfg['name']}"
    return create_engine(url, pool_pre_ping=True)

engine = get_engine()

def query(sql):
    try:
        with engine.connect() as conn:
            return pd.read_sql(text(sql), conn)
    except Exception as e:
        st.error(f"DB error: {e}")
        return pd.DataFrame()

def scalar(sql):
    try:
        with engine.connect() as conn:
            result = conn.execute(text(sql))
            val = result.scalar()
            return val if val is not None else 0
    except:
        return 0

st.markdown("""
<h1 style='margin-bottom:0'>👁️ Face Tracker — Live Dashboard</h1>
<p style='color:gray;margin-top:4px'>Real-time visitor monitoring powered by YOLOv8 + ArcFace + ByteTrack</p>
<hr>
""", unsafe_allow_html=True)

refresh_rate = st.sidebar.slider("Refresh interval (seconds)", 2, 30, 5)
st.sidebar.markdown("---")
st.sidebar.markdown("**System Info**")
st.sidebar.markdown("- Model: YOLOv8n-face")
st.sidebar.markdown("- Embeddings: ArcFace 512-dim")
st.sidebar.markdown("- Tracker: ByteTrack")
st.sidebar.markdown("- DB: PostgreSQL")
st.sidebar.markdown("---")

col1, col2, col3, col4 = st.columns(4)

unique_visitors = scalar("SELECT COUNT(*) FROM persons")
total_entries   = scalar("SELECT COUNT(*) FROM face_events WHERE event_type='ENTRY'")
total_exits     = scalar("SELECT COUNT(*) FROM face_events WHERE event_type='EXIT'")
active_now      = scalar("""
    SELECT COUNT(DISTINCT person_uid) FROM face_events
    WHERE event_type='ENTRY'
    AND person_uid NOT IN (
        SELECT DISTINCT person_uid FROM face_events
        WHERE event_type='EXIT'
        AND timestamp > NOW() - INTERVAL '30 seconds'
    )
    AND timestamp > NOW() - INTERVAL '5 minutes'
""")

col1.metric("🧑 Unique Visitors", unique_visitors)
col2.metric("🚪 Total Entries",   total_entries)
col3.metric("🚶 Total Exits",     total_exits)
col4.metric("👀 Active Now",      active_now)

st.markdown("---")

left, right = st.columns([1.2, 1])

with left:
    st.subheader("👤 Registered Persons")

    persons_df = query("""
        SELECT
            person_uid      AS "Person ID",
            TO_CHAR(first_seen, 'YYYY-MM-DD HH24:MI:SS') AS "First Seen",
            TO_CHAR(last_seen,  'YYYY-MM-DD HH24:MI:SS') AS "Last Seen",
            visit_count     AS "Visits"
        FROM persons
        ORDER BY first_seen DESC
    """)

    if persons_df.empty:
        st.info("No persons registered yet. Start main.py to begin tracking.")
    else:
        st.dataframe(
            persons_df,
            use_container_width=True,
            hide_index=True,
            height=320
        )

#Recent Events Feed 
with right:
    st.subheader("📋 Recent Events")

    events_df = query("""
        SELECT
            event_type                                        AS "Event",
            person_uid                                        AS "Person",
            TO_CHAR(timestamp, 'HH24:MI:SS')                 AS "Time",
            frame_number                                      AS "Frame",
            ROUND(CAST(confidence AS numeric), 2)            AS "Conf"
        FROM face_events
        ORDER BY timestamp DESC
        LIMIT 30
    """)

    if events_df.empty:
        st.info("No events logged yet.")
    else:
        def color_event(val):
            if val == "ENTRY":
                return "background-color: #d4edda; color: #155724"
            elif val == "EXIT":
                return "background-color: #f8d7da; color: #721c24"
            return ""

        styled = events_df.style.applymap(
            color_event, subset=["Event"]
        )
        st.dataframe(styled, use_container_width=True,
                     hide_index=True, height=320)

st.markdown("---")

st.subheader("🖼️ Registered Face Crops")

crops_dir = "data/crops"
if os.path.exists(crops_dir):
    crop_files = sorted([
        f for f in os.listdir(crops_dir)
        if f.endswith("_registered.jpg") or "entry" in f
    ])[:16]

    if crop_files:
        cols = st.columns(8)
        for i, fname in enumerate(crop_files):
            person_id = fname.split("_")[0] + "_" + fname.split("_")[1]
            with cols[i % 8]:
                try:
                    st.image(
                        os.path.join(crops_dir, fname),
                        caption=person_id,
                        use_container_width=True
                    )
                except:
                    pass
    else:
        st.info("No face crops saved yet.")
else:
    st.info("Crops directory not found. Run main.py first.")

st.markdown("---")

#Visitor Log History
st.subheader("📊 Session History")

log_df = query("""
    SELECT
        TO_CHAR(date, 'YYYY-MM-DD HH24:MI')  AS "Session",
        unique_visitor_count                   AS "Unique Visitors",
        total_events                           AS "Total Events",
        notes                                  AS "Notes"
    FROM visitor_log
    ORDER BY date DESC
""")

if log_df.empty:
    st.info("No session history yet. Sessions are saved on clean shutdown (press Q).")
else:
    st.dataframe(log_df, use_container_width=True, hide_index=True)

# ── Footer ───────────────────────────────────────────────────
st.caption(f"Last refreshed: {datetime.now().strftime('%H:%M:%S')} · "
           f"Auto-refreshes every {refresh_rate}s · ")

import time
time.sleep(refresh_rate)
st.rerun()